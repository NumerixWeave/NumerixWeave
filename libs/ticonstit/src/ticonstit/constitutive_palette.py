"""Constitutive parameter palettes: many parameter rows per compiled group.

Entry points: :class:`ConstitutiveSignature` (compile-time key; parameter values
and orientations never enter it), :class:`ConstitutiveParamPalette` (criterion
rows), :class:`FullConstitutiveParamPalette` (elastic + hardening + criterion +
thermal rows). Per point, ``constit_param_id`` and ``orient_id`` index rows and
rotations independently. Stress is raw tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Any

import numpy as np
import taichi as ti

RAW_TENSORIAL_VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")

# Physical Yld shear coefficient -> raw tensorial Voigt axis, applied before storage.
YLD_SOURCE_SHEAR_TO_RAW = MappingProxyType({"c44": "xy", "c55": "xz", "c66": "yz"})

SIGNATURE_FIELDS = (
    "strain_formulation",
    "criterion_class",
    "hardening_class",
    "elastic_class",
    "phase_field_mode",
    "eos_mode",
    "integration_algorithm",
    "dtype",
)

# Only sharpens the leaked-key error; the allow-list is ``SIGNATURE_FIELDS``.
_SIGNATURE_LEAKAGE_MARKERS = (
    "params",
    "parameters",
    "coefficients",
    "exponent",
    "criterion_params",
    "orientation",
    "orient_id",
    "orient_ids",
    "rotation",
    "rotation_matrix",
    "R",
)

__all__ = [
    "CRITERION_PARAM_SCHEMAS",
    "RAW_TENSORIAL_VOIGT_ORDER",
    "SIGNATURE_FIELDS",
    "YLD_SOURCE_SHEAR_TO_RAW",
    "ConstitutiveParamPalette",
    "ConstitutiveSignature",
    "CriterionParamRow",
    "CriterionParamSchema",
    "FullConstitutiveParamPalette",
    "FullConstitutiveRow",
    "ParamBlockSchema",
    "UploadedFullPalette",
    "UploadedParamPalette",
    "criterion_param_schema",
    "upload_orientation_fields",
    "yld_source_row",
]


@dataclass(frozen=True)
class ConstitutiveSignature:
    """Immutable compile-time group key; equality is by the eight fields only."""

    strain_formulation: str
    criterion_class: str
    hardening_class: str
    elastic_class: str
    phase_field_mode: str
    eos_mode: str
    integration_algorithm: str
    dtype: Any

    def __post_init__(self) -> None:
        for name in SIGNATURE_FIELDS:
            if name == "dtype":
                continue
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise TypeError(f"ConstitutiveSignature.{name} must be a non-empty string.")
        if self.dtype not in (ti.f32, ti.f64):
            raise TypeError("ConstitutiveSignature.dtype must be ti.f32 or ti.f64.")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ConstitutiveSignature:
        """Build from a mapping whose keys are exactly :data:`SIGNATURE_FIELDS`."""

        if not isinstance(mapping, Mapping):
            raise TypeError("signature mapping must be a mapping.")
        keys = set(mapping)
        allowed = set(SIGNATURE_FIELDS)
        leaked = sorted(keys - allowed)
        if leaked:
            markers = sorted(set(leaked) & set(_SIGNATURE_LEAKAGE_MARKERS))
            hint = f" (parameter/orientation leakage: {markers})" if markers else ""
            raise ValueError(
                f"Signature mapping contains keys outside the compile-time key: "
                f"{leaked}{hint}. Parameter values and orientations are not part "
                f"of the signature."
            )
        missing = sorted(allowed - keys)
        if missing:
            raise ValueError(f"Signature mapping missing required keys: {missing}.")
        return cls(**{name: mapping[name] for name in SIGNATURE_FIELDS})


@dataclass(frozen=True)
class CriterionParamSchema:
    """Flat criterion-parameter layout; ``param_names`` is the host and device column order."""

    criterion_class: str
    param_names: tuple[str, ...]
    required: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError("CriterionParamSchema param_names must be unique.")
        unknown = sorted(set(self.required) - set(self.param_names))
        if unknown:
            raise ValueError(
                f"CriterionParamSchema.required names {unknown} are not in param_names."
            )

    @property
    def n_params(self) -> int:
        return len(self.param_names)


def _yld_transformation_names(prefix: str) -> tuple[str, ...]:
    """Names for one Yld transformation, source order with shear mapped to raw axes."""

    return (
        f"{prefix}_c12",
        f"{prefix}_c13",
        f"{prefix}_c21",
        f"{prefix}_c23",
        f"{prefix}_c31",
        f"{prefix}_c32",
        f"{prefix}_c_xy",  # source c44
        f"{prefix}_c_xz",  # source c55
        f"{prefix}_c_yz",  # source c66
    )


_YLD2004_NAMES = (
    "exponent",
    *_yld_transformation_names("p"),
    *_yld_transformation_names("pp"),
)
_YLD2011_NAMES = (
    "exponent",
    *_yld_transformation_names("p"),
    *_yld_transformation_names("pp"),
    *_yld_transformation_names("ppp"),
)

# ``nixon_j2j3`` is absent: its parameters are tables, not a flat vector.
CRITERION_PARAM_SCHEMAS = MappingProxyType(
    {
        "j2": CriterionParamSchema("j2", (), ()),
        "hill48": CriterionParamSchema(
            "hill48",
            # Hill shear convention: L->yz, M->xz, N->xy.
            ("F", "G", "H", "L", "M", "N"),
            ("F", "G", "H", "L", "M", "N"),
        ),
        "yld2004_18p": CriterionParamSchema("yld2004_18p", _YLD2004_NAMES, _YLD2004_NAMES),
        "yld2011_27p": CriterionParamSchema("yld2011_27p", _YLD2011_NAMES, _YLD2011_NAMES),
    }
)


def criterion_param_schema(criterion_class: str) -> CriterionParamSchema:
    """Return the registered flat schema for ``criterion_class`` or raise."""

    try:
        return CRITERION_PARAM_SCHEMAS[criterion_class]
    except KeyError as exc:
        raise KeyError(
            f"No flat criterion-parameter schema registered for "
            f"{criterion_class!r}; pass an explicit schema= to the palette. "
            f"available={sorted(CRITERION_PARAM_SCHEMAS)}"
        ) from exc


def yld_source_row(exponent: float, coefficients: Sequence[float]) -> dict[str, float]:
    """Map a physical Yld source row to raw-tensorial criterion-parameter keys.

    ``coefficients``: 18 (Yld2004-18p) or 27 (Yld2011-27p), each group of nine
    ordered ``(c12, c13, c21, c23, c31, c32, c44, c55, c66)``; ``c44/c55/c66``
    land at the ``xy/xz/yz`` slots.
    """

    coeffs = [float(c) for c in coefficients]
    if len(coeffs) == 18:
        prefixes = ("p", "pp")
    elif len(coeffs) == 27:
        prefixes = ("p", "pp", "ppp")
    else:
        raise ValueError(
            f"Yld source row needs 18 (Yld2004) or 27 (Yld2011) coefficients, got {len(coeffs)}."
        )
    row: dict[str, float] = {"exponent": float(exponent)}
    for gi, prefix in enumerate(prefixes):
        base = gi * 9
        names = _yld_transformation_names(prefix)
        for k in range(9):
            row[names[k]] = coeffs[base + k]
    return row


def _check_row_index(constit_param_id: int, n_rows: int) -> None:
    """Raise ``IndexError`` unless ``0 <= constit_param_id < n_rows`` (no negative wrap)."""

    if constit_param_id < 0 or constit_param_id >= n_rows:
        raise IndexError(f"constit_param_id {constit_param_id} out of range [0, {n_rows}).")


def _checked_narrow(array, np_dtype, *, what: str, check_underflow: bool = False):
    """Narrow a float64 block to ``np_dtype``; reject overflow to non-finite and,
    with ``check_underflow``, a nonzero value that underflows to zero."""

    source = np.ascontiguousarray(array, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        narrowed = source.astype(np_dtype)
    if not np.isfinite(narrowed).all():
        raise ValueError(
            f"{what}: a host-finite value becomes non-finite when narrowed to "
            f"{np.dtype(np_dtype).name} (overflow); tighten the value or use f64."
        )
    if check_underflow:
        vanished = (source != 0.0) & (np.asarray(narrowed, dtype=np.float64) == 0.0)
        if np.any(vanished):
            raise ValueError(
                f"{what}: a semantically nonzero value underflows to zero when "
                f"narrowed to {np.dtype(np_dtype).name}, changing model semantics; "
                f"tighten the value or use f64."
            )
    return np.ascontiguousarray(narrowed, dtype=np_dtype)


def _validate_criterion_admissibility(criterion_class, values, ti_type) -> None:
    """Apply the criterion classes' own host and device-dtype admissibility checks.

    Without them an inadmissible row reaches the device as a negative ``q**2``
    clamped to zero, silently suppressing yielding. ``j2`` and custom schemas
    are skipped.
    """

    if criterion_class == "hill48":
        from .criteria.hill48 import _validate_coefficients

        _validate_coefficients(values)
    elif criterion_class in ("yld2004_18p", "yld2011_27p"):
        from .criteria.yld_common import make_stress_transformation

        if criterion_class == "yld2004_18p":
            from .criteria.yld2004 import Yld2004Params as _YldParams
        else:
            from .criteria.yld2011 import Yld2011Params as _YldParams

        exponent = values[0]
        coefficients = tuple(values[1:])
        params = _YldParams(exponent, coefficients)

        np_dtype = np.float32 if ti_type == ti.f32 else np.float64
        with np.errstate(over="ignore", invalid="ignore"):
            narrowed_exponent = np_dtype(params.exponent)
        if not np.isfinite(narrowed_exponent):
            raise ValueError(
                f"{criterion_class} exponent must remain finite when represented "
                f"as {np.dtype(np_dtype).name}."
            )
        # An f64 exponent of 1.00000001 narrows to exactly 1.0 in f32 (non-smooth).
        if not (narrowed_exponent > 1.0):
            raise ValueError(
                f"{criterion_class} exponent must remain strictly greater than 1 "
                f"when narrowed to {np.dtype(np_dtype).name} (host exponent "
                f"{float(params.exponent)!r} becomes {float(narrowed_exponent)!r}); "
                f"an ``a == 1`` criterion is non-smooth. Use f64 or increase the "
                f"exponent margin."
            )
        for start in range(0, len(params.coefficients), 9):
            make_stress_transformation(params.coefficients[start : start + 9], dtype=np_dtype)
        if criterion_class == "yld2011_27p":
            from .criteria.yld2011 import _source_normalization

            _source_normalization(narrowed_exponent, np_dtype)


@dataclass(frozen=True)
class CriterionParamRow:
    """One immutable criterion parameter row, ``values`` in ``schema.param_names`` order."""

    criterion_class: str
    names: tuple[str, ...]
    values: tuple[float, ...]

    @classmethod
    def from_mapping(
        cls, schema: CriterionParamSchema, mapping: Mapping[str, Any]
    ) -> CriterionParamRow:
        """Validate and freeze a criterion parameter mapping against ``schema``."""

        if not isinstance(mapping, Mapping):
            raise TypeError(
                f"criterion parameter row must be a mapping, got {type(mapping).__name__}."
            )
        keys = set(mapping)
        allowed = set(schema.param_names)
        unknown = sorted(keys - allowed)
        if unknown:
            raise ValueError(
                f"criterion row for {schema.criterion_class!r} has unknown keys "
                f"{unknown}; allowed={list(schema.param_names)}."
            )
        missing = sorted(set(schema.required) - keys)
        if missing:
            raise ValueError(
                f"criterion row for {schema.criterion_class!r} missing required "
                f"parameters {missing}."
            )
        values = []
        for name in schema.param_names:
            raw = mapping.get(name, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.floating)):
                raise TypeError(f"criterion parameter {name!r} must be a real number.")
            converted = float(raw)
            if not isfinite(converted):
                raise ValueError(f"criterion parameter {name!r} must be finite.")
            values.append(converted)
        return cls(schema.criterion_class, tuple(schema.param_names), tuple(values))

    def as_array(self) -> np.ndarray:
        """Return the row values as a fresh ``(n_params,)`` array."""

        return np.asarray(self.values, dtype=float)


@dataclass(frozen=True)
class UploadedParamPalette:
    """Device view: gather is ``param_field[constit_param_ids_field[p], k]`` (branchless)."""

    signature: ConstitutiveSignature
    param_names: tuple[str, ...]
    param_field: Any
    constit_param_ids_field: Any
    n_rows: int
    n_params: int


@dataclass
class ConstitutiveParamPalette:
    """Immutable criterion parameter rows for one compile-time signature.

    ``constit_param_ids`` is an optional per-point 0-based row index; ``schema``
    defaults to the one registered for ``signature.criterion_class``. Rows are
    copied on construction and validated lazily on first access.
    """

    signature: ConstitutiveSignature
    rows: Any
    constit_param_ids: Any = None
    schema: CriterionParamSchema | None = None

    _validated: bool = field(default=False, init=False, repr=False)
    _rows: tuple[CriterionParamRow, ...] | None = field(default=None, init=False, repr=False)
    _params: np.ndarray | None = field(default=None, init=False, repr=False)
    _ids: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.signature, ConstitutiveSignature):
            raise TypeError(
                "ConstitutiveParamPalette.signature must be a ConstitutiveSignature "
                "(build it with ConstitutiveSignature.from_mapping so parameter/"
                "orientation leakage is rejected)."
            )
        # Copy rows now so later caller mutation cannot reach the palette.
        snapshot: list[Any] = []
        for row in list(self.rows):
            if isinstance(row, CriterionParamRow):
                snapshot.append(row)
            elif isinstance(row, Mapping):
                snapshot.append(dict(row))
            else:
                snapshot.append(row)
        self._raw_rows = snapshot
        if self.constit_param_ids is not None:
            self.constit_param_ids = np.array(self.constit_param_ids, copy=True)

    def _resolve_schema(self) -> CriterionParamSchema:
        if self.schema is not None:
            if self.schema.criterion_class != self.signature.criterion_class:
                raise ValueError(
                    f"schema criterion_class {self.schema.criterion_class!r} does "
                    f"not match signature criterion_class "
                    f"{self.signature.criterion_class!r}."
                )
            return self.schema
        return criterion_param_schema(self.signature.criterion_class)

    def validate(self) -> ConstitutiveParamPalette:
        """Validate rows and per-point index, then freeze them. Idempotent."""

        schema = self._resolve_schema()
        raw_rows = self._raw_rows
        if len(raw_rows) == 0:
            raise ValueError("ConstitutiveParamPalette needs at least one row.")

        frozen_rows: list[CriterionParamRow] = []
        for ri, row in enumerate(raw_rows):
            if isinstance(row, CriterionParamRow):
                if row.criterion_class != schema.criterion_class or tuple(row.names) != tuple(
                    schema.param_names
                ):
                    raise ValueError(
                        f"row {ri} shape is inconsistent with criterion class "
                        f"{schema.criterion_class!r}."
                    )
                frozen_rows.append(row)
            else:
                try:
                    frozen_rows.append(CriterionParamRow.from_mapping(schema, row))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"row {ri}: {exc}") from exc

        for ri, frow in enumerate(frozen_rows):
            try:
                _validate_criterion_admissibility(
                    schema.criterion_class, frow.values, self.signature.dtype
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"row {ri}: {exc}") from exc

        n_params = schema.n_params
        params = np.empty((len(frozen_rows), n_params), dtype=float)
        for ri, frow in enumerate(frozen_rows):
            params[ri, :] = frow.as_array()
        params.setflags(write=False)

        ids: np.ndarray | None = None
        if self.constit_param_ids is not None:
            raw = np.asarray(self.constit_param_ids)
            if not np.issubdtype(raw.dtype, np.integer):
                if not (np.all(np.isfinite(raw)) and np.all(raw == np.floor(raw))):
                    raise ValueError("constit_param_ids must be integer-valued.")
            n = len(frozen_rows)
            lo, hi = int(raw.min()), int(raw.max())
            if lo < 0 or hi >= n:
                raise ValueError(f"constit_param_ids must be in [0, {n}); got range [{lo}, {hi}].")
            ids = raw.astype(np.int32, copy=True)
            ids.setflags(write=False)

        self._rows = tuple(frozen_rows)
        self._params = params
        self._ids = ids
        self._validated = True
        return self

    def _ensure_validated(self) -> None:
        if not self._validated:
            self.validate()

    @property
    def criterion_class(self) -> str:
        return self.signature.criterion_class

    @property
    def param_names(self) -> tuple[str, ...]:
        return self._resolve_schema().param_names

    @property
    def n_rows(self) -> int:
        self._ensure_validated()
        return int(self._params.shape[0])

    @property
    def n_params(self) -> int:
        return self._resolve_schema().n_params

    @property
    def params(self) -> np.ndarray:
        """Read-only ``(n_rows, n_params)`` criterion-parameter array."""

        self._ensure_validated()
        return self._params

    @property
    def resolved_ids(self) -> np.ndarray | None:
        """Per-point ``constit_param_id`` array (int32), or ``None``."""

        self._ensure_validated()
        return self._ids

    def resolve(self, constit_param_id: int) -> np.ndarray:
        """Return a fresh criterion-parameter array for ``constit_param_id``."""

        self._ensure_validated()
        _check_row_index(constit_param_id, self._params.shape[0])
        return np.array(self._params[constit_param_id], dtype=float)

    def resolve_named(self, constit_param_id: int) -> dict[str, float]:
        """Return the ``constit_param_id`` row as a ``{name: value}`` mapping."""

        values = self.resolve(constit_param_id)
        return dict(zip(self.param_names, (float(v) for v in values)))

    def __getitem__(self, constit_param_id: int) -> np.ndarray:
        return self.resolve(constit_param_id)

    def upload(self, ti_type=None) -> UploadedParamPalette:
        """Upload rows and index to Taichi fields; ``ti_type`` must equal ``signature.dtype``.

        ``param_field`` is ``None`` when the criterion has no flat parameters.
        """

        self._ensure_validated()
        if ti_type is None:
            ti_type = self.signature.dtype
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("upload ti_type must be ti.f32 or ti.f64.")
        if ti_type != self.signature.dtype:
            raise ValueError(
                f"upload ti_type {ti_type} does not match signature.dtype "
                f"{self.signature.dtype}; dtype is part of the compile-time "
                f"signature."
            )
        np_dtype = np.float32 if ti_type == ti.f32 else np.float64

        n_rows, n_params = self._params.shape
        # Narrow (checked) before allocating any field so a rejected row places no SNode.
        narrowed_params = None
        if n_params > 0:
            narrowed_params = _checked_narrow(
                self._params,
                np_dtype,
                what=f"{self.signature.criterion_class} criterion parameters",
                check_underflow=True,
            )
        param_field = None
        if narrowed_params is not None:
            param_field = ti.field(dtype=ti_type, shape=(n_rows, n_params))
            param_field.from_numpy(narrowed_params)

        ids_field = None
        if self._ids is not None:
            ids_field = ti.field(dtype=ti.i32, shape=self._ids.shape)
            ids_field.from_numpy(np.ascontiguousarray(self._ids, dtype=np.int32))

        return UploadedParamPalette(
            signature=self.signature,
            param_names=self.param_names,
            param_field=param_field,
            constit_param_ids_field=ids_field,
            n_rows=int(n_rows),
            n_params=int(n_params),
        )

    def __repr__(self) -> str:
        ids_shape = (
            None if self.constit_param_ids is None else np.asarray(self.constit_param_ids).shape
        )
        return (
            f"ConstitutiveParamPalette(criterion_class="
            f"{self.signature.criterion_class!r}, n_rows={len(self._raw_rows)}, "
            f"constit_param_ids_shape={ids_shape})"
        )


@dataclass(frozen=True)
class ParamBlockSchema:
    """Flat named parameter block (elastic or thermal), same contract as :class:`CriterionParamSchema`."""

    block: str
    param_names: tuple[str, ...]
    required: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.block, str) or not self.block:
            raise TypeError("ParamBlockSchema.block must be a non-empty string.")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError("ParamBlockSchema param_names must be unique.")
        unknown = sorted(set(self.required) - set(self.param_names))
        if unknown:
            raise ValueError(f"ParamBlockSchema.required names {unknown} are not in param_names.")

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    def freeze_row(self, mapping: Mapping[str, Any]) -> tuple[float, ...]:
        """Validate ``mapping`` against this block and freeze it into ordered floats."""

        if not isinstance(mapping, Mapping):
            raise TypeError(
                f"{self.block!r} block row must be a mapping, got {type(mapping).__name__}."
            )
        keys = set(mapping)
        allowed = set(self.param_names)
        unknown = sorted(keys - allowed)
        if unknown:
            raise ValueError(
                f"{self.block!r} block row has unknown keys {unknown}; "
                f"allowed={list(self.param_names)}."
            )
        missing = sorted(set(self.required) - keys)
        if missing:
            raise ValueError(f"{self.block!r} block row missing required parameters {missing}.")
        values: list[float] = []
        for name in self.param_names:
            raw = mapping.get(name, 0.0)
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.floating)):
                raise TypeError(f"{self.block!r} block parameter {name!r} must be a real number.")
            converted = float(raw)
            if not isfinite(converted):
                raise ValueError(f"{self.block!r} block parameter {name!r} must be finite.")
            values.append(converted)
        return tuple(values)


@dataclass(frozen=True)
class FullConstitutiveRow:
    """One immutable full row; ``hardening`` is in the carrier's ``PARAM_NAMES`` order."""

    elastic: tuple[float, ...]
    hardening: tuple[float, ...]
    criterion: tuple[float, ...]
    thermal: tuple[float, ...]


_FULL_ROW_BLOCKS = ("elastic", "hardening", "criterion", "thermal")


@dataclass(frozen=True)
class UploadedFullPalette:
    """Device view of a full palette.

    ``constit_param_ids_field[p]`` selects a whole row; ``orient_ids_field[p]``
    selects a rotation in ``R_field`` independently. ``hardening_field`` is a
    ``(n_rows,)`` vector field fed to ``eval_components_params``; the other blocks
    are ``(n_rows, n_block)`` fields, ``None`` when absent.
    """

    signature: ConstitutiveSignature
    hardening_carrier: Any
    hardening_param_names: tuple[str, ...]
    criterion_param_names: tuple[str, ...]
    elastic_param_names: tuple[str, ...]
    thermal_param_names: tuple[str, ...]
    hardening_field: Any
    criterion_field: Any
    elastic_field: Any
    thermal_field: Any
    constit_param_ids_field: Any
    R_field: Any
    orient_ids_field: Any
    n_rows: int


def upload_orientation_fields(orient_palette, ti_type=ti.f64):
    """Upload an :class:`OrientationPalette` (read only) as ``(R_field, orient_ids_field)``.

    ``orient_ids_field`` is ``None`` when the palette has no per-point map.
    """

    if ti_type not in (ti.f32, ti.f64):
        raise TypeError("upload_orientation_fields ti_type must be ti.f32 or ti.f64.")
    np_dtype = np.float32 if ti_type == ti.f32 else np.float64
    R = np.asarray(orient_palette.R_palette, dtype=float)
    n_orient = int(R.shape[0])
    R_field = ti.Matrix.field(3, 3, dtype=ti_type, shape=(n_orient,))
    R_field.from_numpy(np.ascontiguousarray(R, dtype=np_dtype))
    ids_field = None
    orient_ids = orient_palette.orient_ids
    if orient_ids is not None:
        ids = np.asarray(orient_ids)
        ids_field = ti.field(dtype=ti.i32, shape=ids.shape)
        ids_field.from_numpy(np.ascontiguousarray(ids, dtype=np.int32))
    return R_field, ids_field


@dataclass
class FullConstitutiveParamPalette:
    """Full composed parameter palette for one compile-time signature.

    Args:
        rows: mappings ``{"hardening": {...}, "criterion": {...}, "elastic": {...},
            "thermal": {...}}``; ``elastic``/``thermal`` present iff their schema
            is given, ``criterion`` may be empty (e.g. ``j2``).
        hardening_carrier: parametric hardening class; must equal the registered
            class when ``signature.hardening_class`` names one.
        orientation: optional :class:`OrientationPalette`, indexed independently of
            ``constit_param_ids``; never mutated.
    """

    signature: ConstitutiveSignature
    rows: Any
    hardening_carrier: Any
    criterion_schema: CriterionParamSchema | None = None
    elastic_schema: ParamBlockSchema | None = None
    thermal_schema: ParamBlockSchema | None = None
    constit_param_ids: Any = None
    orientation: Any = None

    _validated: bool = field(default=False, init=False, repr=False)
    _rows: tuple[FullConstitutiveRow, ...] | None = field(default=None, init=False, repr=False)
    _criterion_palette: ConstitutiveParamPalette | None = field(
        default=None, init=False, repr=False
    )
    _hardening_params: np.ndarray | None = field(default=None, init=False, repr=False)
    _elastic_params: np.ndarray | None = field(default=None, init=False, repr=False)
    _thermal_params: np.ndarray | None = field(default=None, init=False, repr=False)
    _ids: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.signature, ConstitutiveSignature):
            raise TypeError(
                "FullConstitutiveParamPalette.signature must be a "
                "ConstitutiveSignature (build it with "
                "ConstitutiveSignature.from_mapping so parameter/orientation "
                "leakage is rejected)."
            )
        if self.hardening_carrier is None:
            raise TypeError(
                "FullConstitutiveParamPalette requires a hardening_carrier "
                "(the single compiled hardening class for the group)."
            )
        for attr in ("PARAM_NAMES", "REQUIRED_PARAMS", "make_params"):
            if not hasattr(self.hardening_carrier, attr):
                raise TypeError(
                    f"hardening_carrier must expose the parametric hardening interface; "
                    f"missing {attr!r}."
                )
        snapshot: list[dict[str, Any]] = []
        for row in list(self.rows):
            if not isinstance(row, Mapping):
                snapshot.append(row)
                continue
            copied: dict[str, Any] = {}
            for key, block in row.items():
                copied[key] = dict(block) if isinstance(block, Mapping) else block
            snapshot.append(copied)
        self._raw_rows = snapshot
        if self.constit_param_ids is not None:
            self.constit_param_ids = np.array(self.constit_param_ids, copy=True)

    def _resolve_criterion_schema(self) -> CriterionParamSchema:
        if self.criterion_schema is not None:
            if self.criterion_schema.criterion_class != self.signature.criterion_class:
                raise ValueError(
                    f"criterion_schema class {self.criterion_schema.criterion_class!r}"
                    f" does not match signature criterion_class "
                    f"{self.signature.criterion_class!r}."
                )
            return self.criterion_schema
        return criterion_param_schema(self.signature.criterion_class)

    def _check_hardening_carrier(self) -> None:
        """Reject a carrier that is not the registered class for ``signature.hardening_class``."""

        from .registry import get as _registry_get  # lazy: keep module Taichi-only

        try:
            spec = _registry_get("plasticity", self.signature.hardening_class)
        except KeyError:
            return
        if spec.cls is not self.hardening_carrier:
            raise ValueError(
                f"hardening_carrier {self.hardening_carrier!r} does not match the "
                f"signature.hardening_class {self.signature.hardening_class!r} "
                f"(registered class {spec.cls!r}). Every row shares one hardening "
                f"class."
            )

    def validate(self) -> FullConstitutiveParamPalette:
        """Validate every block of every row and the indices, then freeze. Idempotent."""

        raw_rows = self._raw_rows
        if len(raw_rows) == 0:
            raise ValueError("FullConstitutiveParamPalette needs at least one row.")
        self._check_hardening_carrier()

        crit_schema = self._resolve_criterion_schema()
        carrier = self.hardening_carrier
        hard_names = tuple(carrier.PARAM_NAMES)

        expect_elastic = self.elastic_schema is not None
        expect_thermal = self.thermal_schema is not None

        criterion_rows: list[Any] = []
        frozen_rows: list[FullConstitutiveRow] = []
        hardening_params = np.empty((len(raw_rows), len(hard_names)), dtype=float)
        elastic_params = (
            np.empty((len(raw_rows), self.elastic_schema.n_params), dtype=float)
            if expect_elastic
            else None
        )
        thermal_params = (
            np.empty((len(raw_rows), self.thermal_schema.n_params), dtype=float)
            if expect_thermal
            else None
        )

        for ri, row in enumerate(raw_rows):
            if not isinstance(row, Mapping):
                raise ValueError(
                    f"row {ri} must be a block mapping (keys among "
                    f"{list(_FULL_ROW_BLOCKS)}), got {type(row).__name__}."
                )
            unknown_blocks = sorted(set(row) - set(_FULL_ROW_BLOCKS))
            if unknown_blocks:
                raise ValueError(
                    f"row {ri} has unknown block(s) {unknown_blocks}; allowed="
                    f"{list(_FULL_ROW_BLOCKS)}."
                )
            if "hardening" not in row:
                raise ValueError(f"row {ri} is missing the required 'hardening' block.")
            if "criterion" not in row:
                raise ValueError(f"row {ri} is missing the required 'criterion' block.")
            if ("elastic" in row) != expect_elastic:
                raise ValueError(
                    f"row {ri}: 'elastic' block "
                    f"{'present but no elastic_schema' if 'elastic' in row else 'absent but elastic_schema given'}."
                )
            if ("thermal" in row) != expect_thermal:
                raise ValueError(
                    f"row {ri}: 'thermal' block "
                    f"{'present but no thermal_schema' if 'thermal' in row else 'absent but thermal_schema given'}."
                )

            try:
                hrow = carrier.make_params(row["hardening"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"row {ri} hardening block: {exc}") from exc
            hardening_params[ri, :] = np.asarray(hrow.values, dtype=float)

            elastic_vals: tuple[float, ...] = ()
            if expect_elastic:
                try:
                    elastic_vals = self.elastic_schema.freeze_row(row["elastic"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"row {ri} elastic block: {exc}") from exc
                elastic_params[ri, :] = elastic_vals
            thermal_vals: tuple[float, ...] = ()
            if expect_thermal:
                try:
                    thermal_vals = self.thermal_schema.freeze_row(row["thermal"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"row {ri} thermal block: {exc}") from exc
                thermal_params[ri, :] = thermal_vals

            try:
                crow = CriterionParamRow.from_mapping(crit_schema, row["criterion"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"row {ri} criterion block: {exc}") from exc
            criterion_rows.append(row["criterion"])

            frozen_rows.append(
                FullConstitutiveRow(
                    elastic=tuple(elastic_vals),
                    hardening=tuple(float(v) for v in hrow.values),
                    criterion=tuple(crow.values),
                    thermal=tuple(thermal_vals),
                )
            )

        crit_palette = ConstitutiveParamPalette(
            self.signature,
            criterion_rows,
            constit_param_ids=self.constit_param_ids,
            schema=crit_schema,
        ).validate()

        hardening_params.setflags(write=False)
        if elastic_params is not None:
            elastic_params.setflags(write=False)
        if thermal_params is not None:
            thermal_params.setflags(write=False)

        if (
            self.orientation is not None
            and self.orientation.orient_ids is not None
            and self.constit_param_ids is not None
        ):
            n_orient_pts = int(np.asarray(self.orientation.orient_ids).size)
            n_param_pts = int(np.asarray(self.constit_param_ids).size)
            if n_orient_pts != n_param_pts:
                raise ValueError(
                    f"orient_ids ({n_orient_pts}) and constit_param_ids "
                    f"({n_param_pts}) must be per-point maps of the same length."
                )

        self._rows = tuple(frozen_rows)
        self._criterion_palette = crit_palette
        self._hardening_params = hardening_params
        self._elastic_params = elastic_params
        self._thermal_params = thermal_params
        self._ids = crit_palette.resolved_ids
        self._validated = True
        return self

    def _ensure_validated(self) -> None:
        if not self._validated:
            self.validate()

    @property
    def criterion_class(self) -> str:
        return self.signature.criterion_class

    @property
    def hardening_class(self) -> str:
        return self.signature.hardening_class

    @property
    def n_rows(self) -> int:
        self._ensure_validated()
        return int(self._hardening_params.shape[0])

    @property
    def hardening_param_names(self) -> tuple[str, ...]:
        return tuple(self.hardening_carrier.PARAM_NAMES)

    @property
    def criterion_param_names(self) -> tuple[str, ...]:
        return self._resolve_criterion_schema().param_names

    @property
    def elastic_param_names(self) -> tuple[str, ...]:
        return () if self.elastic_schema is None else self.elastic_schema.param_names

    @property
    def thermal_param_names(self) -> tuple[str, ...]:
        return () if self.thermal_schema is None else self.thermal_schema.param_names

    @property
    def criterion_palette(self) -> ConstitutiveParamPalette:
        self._ensure_validated()
        return self._criterion_palette

    @property
    def resolved_ids(self) -> np.ndarray | None:
        self._ensure_validated()
        return self._ids

    def resolve(self, constit_param_id: int) -> FullConstitutiveRow:
        """Return the immutable :class:`FullConstitutiveRow` for ``constit_param_id``."""

        self._ensure_validated()
        _check_row_index(constit_param_id, self._hardening_params.shape[0])
        return self._rows[constit_param_id]

    def resolve_hardening(self, constit_param_id: int) -> np.ndarray:
        """Fresh hardening-parameter array (``PARAM_NAMES`` order) for the row."""

        self._ensure_validated()
        _check_row_index(constit_param_id, self._hardening_params.shape[0])
        return np.array(self._hardening_params[constit_param_id], dtype=float)

    def resolve_criterion(self, constit_param_id: int) -> np.ndarray:
        """Fresh criterion-parameter array for the row."""

        self._ensure_validated()
        _check_row_index(constit_param_id, self._hardening_params.shape[0])
        return self._criterion_palette.resolve(constit_param_id)

    def __getitem__(self, constit_param_id: int) -> FullConstitutiveRow:
        return self.resolve(constit_param_id)

    def upload(self, ti_type=None) -> UploadedFullPalette:
        """Upload every block, the row index and the orientation to Taichi fields.

        ``ti_type`` must equal ``signature.dtype``; at ``ti.f32`` rows are rounded.
        """

        self._ensure_validated()
        if ti_type is None:
            ti_type = self.signature.dtype
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("upload ti_type must be ti.f32 or ti.f64.")
        if ti_type != self.signature.dtype:
            raise ValueError(
                f"upload ti_type {ti_type} does not match signature.dtype "
                f"{self.signature.dtype}; dtype is part of the compile-time "
                f"signature."
            )
        np_dtype = np.float32 if ti_type == ti.f32 else np.float64

        n_rows = int(self._hardening_params.shape[0])

        # Narrow (checked) before allocating any field so a rejected row places no SNode.
        narrowed_hardening = _checked_narrow(
            self._hardening_params,
            np_dtype,
            what="hardening parameters",
            check_underflow=True,
        )
        narrowed_elastic = None
        if self._elastic_params is not None and self._elastic_params.shape[1] > 0:
            narrowed_elastic = _checked_narrow(
                self._elastic_params,
                np_dtype,
                what="elastic parameters",
                check_underflow=True,
            )
        narrowed_thermal = None
        if self._thermal_params is not None and self._thermal_params.shape[1] > 0:
            narrowed_thermal = _checked_narrow(
                self._thermal_params,
                np_dtype,
                what="thermal parameters",
                check_underflow=True,
            )

        crit_up = self._criterion_palette.upload(ti_type)

        n_hard = int(self._hardening_params.shape[1])
        hardening_field = ti.Vector.field(n_hard, dtype=ti_type, shape=(n_rows,))
        hardening_field.from_numpy(narrowed_hardening)

        elastic_field = None
        if narrowed_elastic is not None:
            elastic_field = ti.field(dtype=ti_type, shape=self._elastic_params.shape)
            elastic_field.from_numpy(narrowed_elastic)
        thermal_field = None
        if narrowed_thermal is not None:
            thermal_field = ti.field(dtype=ti_type, shape=self._thermal_params.shape)
            thermal_field.from_numpy(narrowed_thermal)

        R_field = None
        orient_ids_field = None
        if self.orientation is not None:
            R_field, orient_ids_field = upload_orientation_fields(self.orientation, ti_type)

        return UploadedFullPalette(
            signature=self.signature,
            hardening_carrier=self.hardening_carrier,
            hardening_param_names=self.hardening_param_names,
            criterion_param_names=self.criterion_param_names,
            elastic_param_names=self.elastic_param_names,
            thermal_param_names=self.thermal_param_names,
            hardening_field=hardening_field,
            criterion_field=crit_up.param_field,
            elastic_field=elastic_field,
            thermal_field=thermal_field,
            constit_param_ids_field=crit_up.constit_param_ids_field,
            R_field=R_field,
            orient_ids_field=orient_ids_field,
            n_rows=n_rows,
        )

    def __repr__(self) -> str:
        ids_shape = (
            None if self.constit_param_ids is None else np.asarray(self.constit_param_ids).shape
        )
        return (
            f"FullConstitutiveParamPalette(criterion_class="
            f"{self.signature.criterion_class!r}, hardening_class="
            f"{self.signature.hardening_class!r}, n_rows={len(self._raw_rows)}, "
            f"constit_param_ids_shape={ids_shape})"
        )

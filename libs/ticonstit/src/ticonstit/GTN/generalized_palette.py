"""Independently indexed GTN/criterion/hardening/orientation data palettes.

``GeneralizedGTNPalette`` feeds typed row data to one compiled material-frame
core; rotation is applied by the consumer. Every material value of a row (GTN card,
criterion row, hardening row and rate floor, elastic matrix, heating factor) is read
from a field, so a new card reuses the compiled kernel. ``GeneralizedGTNCard`` is the
host form of one material card. ``GeneralizedHill48PaletteCriterion`` maps Hill48 rows
onto J2; ``GeneralizedPowerLawHardening`` adapts the three power-law-rate carriers with
a zero-rate gate and rate floor, and ``GeneralizedCarrierHardening`` adapts any
separable carrier through its own ``eval_components`` with the same floor rule.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import taichi as ti

from ticonstit.constitutive_palette import ConstitutiveParamPalette, upload_orientation_fields
from ticonstit.criteria.base import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping
from ticonstit.criteria.j2 import J2Criterion
from ticonstit.GTN.generalized_anisotropic import (
    GENERALIZED_GTN_PARAM_NAMES,
    GeneralizedGTNParams,
)
from ticonstit.orientation import OrientationPalette
from ticonstit.Stress_models.PlasticityModels import PowerLawModel, PowerLawSimp, VoceHardeningModel
from ticonstit.utils.exact_zero import exact_zero_like

_GTN_ROW_SIZE = len(GENERALIZED_GTN_PARAM_NAMES)
_METRIC = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_DEV = np.eye(6)
_DEV[:3, :3] -= 1.0 / 3.0


def _narrow_checked(values, dtype, name):
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        narrowed = arr.astype(dtype)
    if not np.all(np.isfinite(narrowed)):
        raise ValueError(f"{name} overflows the selected dtype")
    if np.any((arr != 0) & (narrowed == 0)):
        raise ValueError(f"{name} underflows the selected dtype")
    return np.ascontiguousarray(narrowed)


def _indices(values, size, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite integer indices")
    if np.any(a != np.floor(a)) or np.any(a < 0) or np.any(a >= size):
        raise ValueError(f"{name} out of range [0, {size}) or not integer-valued")
    return np.array(a, dtype=np.int32, copy=True, order="C")


def hill_j2_transform(row):
    """Return ``A`` with ``A^T (3/2 G Pdev) A`` equal to the Hill48 quadratic of ``row``.

    ``q = J2(A Pdev sigma)``; ``G`` is the tensor (shear-doubling) Voigt metric.
    """
    F, G, H, L, M, N = [float(row[name]) for name in ("F", "G", "H", "L", "M", "N")]
    values = np.array([F, G, H, L, M, N])
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Hill coefficients must be finite and positive")
    P = np.zeros((6, 6))
    P[:3, :3] = [[G + H, -H, -G], [-H, F + H, -F], [-G, -F, F + G]]
    P[3:, 3:] = np.diag([2 * N, 2 * M, 2 * L])
    eig, vectors = np.linalg.eigh(P)
    scale = np.max(eig)
    band = 256 * np.finfo(float).eps * scale
    if abs(eig[0]) > band or np.any(eig[1:] <= 0):
        raise ValueError("Hill quadratic must have exactly one hydrostatic null direction")
    # Removing the known null eigenvalue avoids sqrt(eps) contamination.
    eig[0] = 0.0
    root = (vectors * np.sqrt(eig)) @ vectors.T
    invrootG = np.diag([1.0, 1.0, 1.0, 2**-0.5, 2**-0.5, 2**-0.5])
    A = _DEV @ (invrootG @ (math.sqrt(2 / 3) * root)) @ _DEV
    recovered = A.T @ (1.5 * _METRIC @ _DEV) @ A
    if np.max(np.abs(recovered - P)) > 2048 * np.finfo(float).eps * scale:
        raise ValueError("Hill-to-J2 transform does not reproduce the canonical quadratic")
    return A


@ti.data_oriented
class GeneralizedHill48PaletteCriterion:
    """Hill48 criterion evaluated as J2 of the per-row transformed stress ``A Pdev sigma``.

    Normal and Hessian pullbacks use ``G^-1 Pdev^T A^T G``, not a Euclidean transform.
    """

    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, ti_type=ti.f64):
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("criterion dtype must be f32 or f64")
        self.float_ti = ti_type
        self.j2 = J2Criterion()

    def validate_params(self, params):
        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        return ti.types.matrix(6, 6, ti_type)

    def encode_palette_row(self, row):
        return hill_j2_transform(row)

    @ti.func
    def _project(self, v):
        # Equal normals project to an exact zero diagonal, as in criteria.j2._j2_state.
        out = v
        p = (v[0] + v[1] + v[2]) / ti.cast(3.0, self.float_ti)
        equal_normals = (v[0] == v[1]) & (v[1] == v[2])
        for i in ti.static(range(3)):
            out[i] = ti.select(equal_normals, exact_zero_like(v[i]), v[i] - p)
        return out

    @ti.func
    def _metric(self, v):
        out = v
        for i in ti.static(range(3, 6)):
            out[i] *= ti.cast(2.0, self.float_ti)
        return out

    @ti.func
    def _pull_normal(self, A, n):
        out = self._project(A.transpose() @ self._metric(n))
        for i in ti.static(range(3, 6)):
            out[i] *= ti.cast(0.5, self.float_ti)
        return out

    @ti.func
    def value(self, sigma, peeq, params):
        return self.j2.value(params @ self._project(sigma), peeq, ti.cast(0.0, self.float_ti))

    @ti.func
    def value_grad(self, sigma, peeq, params):
        q, n, qa = self.j2.value_grad(
            params @ self._project(sigma), peeq, ti.cast(0.0, self.float_ti)
        )
        return q, self._pull_normal(params, n), qa

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        q, n, h, qa, na = self.j2.value_grad_hess(
            params @ self._project(sigma), peeq, ti.cast(0.0, self.float_ti)
        )
        projector = ti.Matrix.identity(self.float_ti, 6)
        for i, j in ti.static(ti.ndrange(3, 3)):
            projector[i, j] -= ti.cast(1.0 / 3.0, self.float_ti)
        gh = h
        for i in ti.static(range(3, 6)):
            for j in ti.static(range(6)):
                gh[i, j] *= ti.cast(2.0, self.float_ti)
        pulled = projector.transpose() @ params.transpose() @ gh @ params @ projector
        for i in ti.static(range(3, 6)):
            for j in ti.static(range(6)):
                pulled[i, j] *= ti.cast(0.5, self.float_ti)
        return q, self._pull_normal(params, n), pulled, qa, self._pull_normal(params, na)


@ti.data_oriented
class GeneralizedPowerLawHardening:
    """Product hardening ``S = R H Q`` over an existing carrier, with its own rate factor ``H``.

    ``H = (max(rate, floor)/edot0)^m`` with zero derivative below the floor.
    Supports Voce, PowerLawModel and PowerLawSimp carriers only; other carriers
    (Johnson-Cook's logarithmic rate factor) go through ``GeneralizedCarrierHardening``.
    """

    CARRIERS = (VoceHardeningModel, PowerLawModel, PowerLawSimp)
    supports_param_rows = True

    def __init__(self, carrier, rate_floor=None):
        if type(carrier) not in self.CARRIERS:
            raise TypeError(
                "G0 palette supports VoceHardeningModel, PowerLawModel or PowerLawSimp only; "
                "use GeneralizedCarrierHardening for other carriers"
            )
        self.carrier = carrier
        self.float_ti = carrier.float_ti
        self.PARAM_NAMES = tuple(carrier.PARAM_NAMES)
        self.rate_sensitive = type(carrier) is not PowerLawSimp
        self.m_index = self.PARAM_NAMES.index("m") if self.rate_sensitive else 0
        self.edot_index = self.PARAM_NAMES.index("edot0") if self.rate_sensitive else 0
        default_row = self.make_params(carrier.default_param_row.as_dict())
        self.default_params = default_row.as_vector(self.float_ti)
        chosen_floor = self.default_floor(carrier.default_param_row)
        if rate_floor is not None:
            chosen_floor = rate_floor
        self.validate_floor(carrier.default_param_row, chosen_floor)
        self.rate_floor = float(chosen_floor)

    def default_floor(self, row):
        """``1e-12 edot0`` for a rate-sensitive row, else zero."""
        return 1e-12 * float(row["edot0"]) if self.rate_sensitive else 0.0

    def make_params(self, mapping):
        row = self.carrier.make_params(dict(mapping))
        if row["sigma0"] <= 0:
            raise ValueError("G0 sigma0 must be positive")
        if "Q_inf" in self.PARAM_NAMES and row["Q_inf"] < 0:
            raise ValueError("G0 Voce Q_inf must be nonnegative")
        if "K" in self.PARAM_NAMES and row["K"] < 0:
            raise ValueError("G0 PowerLawSimp K must be nonnegative")
        return row

    def validate_floor(self, row, floor):
        if isinstance(floor, bool) or not math.isfinite(float(floor)) or floor < 0:
            raise ValueError("rate_floor must be finite and nonnegative")
        m = row["m"] if self.rate_sensitive else 0.0
        if m > 0 and floor <= 0:
            raise ValueError("rate-sensitive G0 row needs a positive rate_floor")

    @ti.func
    def eval_components_params(self, alpha, rate, temperature, yield_scale, params, rate_floor):
        R, _H, Q, Ra, _Hr, Qt = self.carrier.eval_components_params(
            alpha, ti.max(rate, rate_floor), temperature, yield_scale, params
        )
        H = ti.cast(1.0, self.float_ti)
        Hr = ti.cast(0.0, self.float_ti)
        if ti.static(self.rate_sensitive):
            m, edot0 = params[self.m_index], params[self.edot_index]
            if m != ti.cast(0.0, self.float_ti):
                H = ti.pow(ti.max(rate, rate_floor) / edot0, m)
                if rate >= rate_floor:
                    Hr = m * H / rate
        return R, H, Q, Ra, Hr, Qt

    @ti.func
    def static_yield_params(self, alpha, temperature, yield_scale, params, rate_floor):
        R, H, Q, Ra, _Hr, _Qt = self.eval_components_params(
            alpha, ti.cast(0.0, self.float_ti), temperature, yield_scale, params, rate_floor
        )
        return (R * H) * Q, (Ra * H) * Q

    @ti.func
    def eval_components(self, alpha, rate, temperature, yield_scale):
        return self.eval_components_params(
            alpha,
            rate,
            temperature,
            yield_scale,
            self.default_params,
            ti.cast(self.rate_floor, self.float_ti),
        )

    @ti.func
    def static_yield(self, alpha, temperature, yield_scale):
        return self.static_yield_params(
            alpha,
            temperature,
            yield_scale,
            self.default_params,
            ti.cast(self.rate_floor, self.float_ti),
        )


@ti.kernel
def _carrier_rate_factor(carrier: ti.template(), rate: ti.f64, out: ti.types.ndarray()):
    # Rate factor and its slope at one rate; H is independent of alpha and T for a
    # separable carrier, so any admissible alpha and temperature give the same value.
    zero = ti.cast(0.0, carrier.float_ti)
    _R, H, _Q, _Ra, Hr, _Qt = carrier.eval_components(
        zero, ti.cast(rate, carrier.float_ti), zero, ti.cast(1.0, carrier.float_ti)
    )
    out[0] = ti.cast(H, ti.f64)
    out[1] = ti.cast(Hr, ti.f64)


@ti.kernel
def _carrier_rate_factor_row(
    carrier: ti.template(),
    rate: ti.f64,
    values: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    # As _carrier_rate_factor, with the carrier values taken from a row.
    ft = carrier.float_ti
    params = ti.Vector.zero(ft, ti.static(len(carrier.PARAM_NAMES)))
    for k in ti.static(range(len(carrier.PARAM_NAMES))):
        params[k] = ti.cast(values[k], ft)
    zero = ti.cast(0.0, ft)
    _R, H, _Q, _Ra, Hr, _Qt = carrier.eval_components_params(
        zero, ti.cast(rate, ft), zero, ti.cast(1.0, ft), params
    )
    out[0] = ti.cast(H, ti.f64)
    out[1] = ti.cast(Hr, ti.f64)


@ti.data_oriented
class GeneralizedCarrierHardening:
    """Product hardening ``S = R H Q`` from a separable carrier's own components.

    The carrier is any object with a device ``eval_components(alpha, rate, T, yield_scale)``
    returning ``(R, H, Q, R_alpha, H_rate, Q_T)``. Its own rate factor is used, evaluated at
    ``max(rate, rate_floor)``; below the floor the rate derivative is zero, so the strength
    is constant there and the zero-rate (static) strength is ``(R H(floor)) Q``, formed in
    the same product order the core uses, so the two paths agree bit for bit. At the floor
    the right derivative is returned.

    The floor is a property of the material law, chosen by the caller: for Johnson-Cook it
    is the reference rate ``edot0``, so the logarithmic factor ``1 + C ln(rate/edot0)`` never
    drops below one. Construction evaluates ``H(floor)`` once on the device and refuses a
    non-positive or non-finite value, which would make the static strength vanish.

    A carrier with typed rows (``PARAM_NAMES``, ``make_params`` and a device
    ``eval_components_params``, as Johnson-Cook has) supports palette rows
    (``supports_param_rows``): its values then come from the payload. With
    ``floor_at_reference_rate`` the rate floor of each row is that row's ``edot0``, the
    rule Johnson-Cook needs; otherwise every row defaults to ``rate_floor``.
    """

    def __init__(self, carrier, rate_floor, *, floor_at_reference_rate=False):
        bound = getattr(carrier, "eval_components", None)
        if not callable(bound):
            raise TypeError("hardening carrier must provide device eval_components")
        if isinstance(rate_floor, bool) or not math.isfinite(float(rate_floor)):
            raise ValueError("rate_floor must be finite and nonnegative")
        if float(rate_floor) < 0.0:
            raise ValueError("rate_floor must be finite and nonnegative")
        self.carrier = carrier
        self.float_ti = getattr(carrier, "float_ti", ti.f64)
        self.rate_floor = float(rate_floor)
        self.supports_param_rows = (
            callable(getattr(carrier, "eval_components_params", None))
            and callable(getattr(carrier, "make_params", None))
            and hasattr(carrier, "PARAM_NAMES")
            and hasattr(carrier, "default_param_row")
        )
        self.floor_at_reference_rate = bool(floor_at_reference_rate)
        if self.floor_at_reference_rate and not (
            self.supports_param_rows and "edot0" in carrier.PARAM_NAMES
        ):
            raise ValueError("floor_at_reference_rate needs a typed carrier with an edot0 value")
        probe = np.zeros(2, dtype=np.float64)
        if self.supports_param_rows:
            self.PARAM_NAMES = tuple(carrier.PARAM_NAMES)
            # The row form of the probe: the baked form would put the card's values into
            # a kernel and recompile it for every new card (see lesson L20261125-akaa).
            row = carrier.default_param_row
            values = np.array([float(row[n]) for n in self.PARAM_NAMES], np.float64)
            _carrier_rate_factor_row(carrier, self.rate_floor, values, probe)
        else:
            _carrier_rate_factor(carrier, self.rate_floor, probe)
        if not (math.isfinite(probe[0]) and probe[0] > 0.0 and math.isfinite(probe[1])):
            raise ValueError(
                f"carrier rate factor at the rate floor must be finite and positive "
                f"(H({self.rate_floor!r}) = {probe[0]!r})"
            )
        self.static_rate_factor = float(probe[0])

    def make_params(self, mapping):
        return self.carrier.make_params(dict(mapping))

    def default_floor(self, row):
        """The row's ``edot0`` under ``floor_at_reference_rate``, else ``rate_floor``."""
        if self.floor_at_reference_rate:
            return float(row["edot0"])
        return self.rate_floor

    def validate_floor(self, row, floor):
        """Refuse a floor that is negative, not finite, or where the row's ``H`` is not positive."""
        if isinstance(floor, bool) or not math.isfinite(float(floor)) or float(floor) < 0.0:
            raise ValueError("rate_floor must be finite and nonnegative")
        values = np.array([float(row[name]) for name in self.PARAM_NAMES], dtype=np.float64)
        probe = np.zeros(2, dtype=np.float64)
        _carrier_rate_factor_row(self.carrier, float(floor), values, probe)
        if not (math.isfinite(probe[0]) and probe[0] > 0.0 and math.isfinite(probe[1])):
            raise ValueError(
                f"carrier rate factor at the rate floor must be finite and positive "
                f"(H({float(floor)!r}) = {probe[0]!r})"
            )

    @ti.func
    def eval_components_params(self, alpha, rate, temperature, yield_scale, params, rate_floor):
        R, H, Q, Ra, Hr, Qt = self.carrier.eval_components_params(
            alpha, ti.max(rate, rate_floor), temperature, yield_scale, params
        )
        if rate < rate_floor:
            Hr = ti.cast(0.0, self.float_ti)
        return R, H, Q, Ra, Hr, Qt

    @ti.func
    def static_yield_params(self, alpha, temperature, yield_scale, params, rate_floor):
        R, H, Q, Ra, _Hr, _Qt = self.eval_components_params(
            alpha, ti.cast(0.0, self.float_ti), temperature, yield_scale, params, rate_floor
        )
        return (R * H) * Q, (Ra * H) * Q

    @ti.func
    def eval_components(self, alpha, rate, temperature, yield_scale):
        floor = ti.cast(self.rate_floor, self.float_ti)
        R, H, Q, Ra, Hr, Qt = self.carrier.eval_components(
            alpha, ti.max(rate, floor), temperature, yield_scale
        )
        if rate < floor:
            Hr = ti.cast(0.0, self.float_ti)
        return R, H, Q, Ra, Hr, Qt

    @ti.func
    def static_yield(self, alpha, temperature, yield_scale):
        R, H, Q, Ra, _Hr, _Qt = self.eval_components(
            alpha, ti.cast(0.0, self.float_ti), temperature, yield_scale
        )
        return (R * H) * Q, (Ra * H) * Q


def _check_compiled_structure(core, gtn_cards, stiffness):
    """Refuse cards that do not fit the structure the payload core compiles in.

    The core keeps the zero entries of its constructor's elastic matrix and the absent
    nucleation and shear terms of its constructor card as compile-time zeros (see
    ``GeneralizedGTNReturn``); a card that needs one of them must be given to a behaviour
    built from such a card.
    """
    pattern = np.asarray(core.elastic_pattern, dtype=bool)
    outside = np.any((stiffness != 0) & ~pattern, axis=(1, 2))
    if np.any(outside):
        raise ValueError(
            f"elastic matrix of card {int(np.argmax(outside))} has nonzero entries where "
            "the compiled behaviour's matrix is zero; build the behaviour from a card with "
            "this elastic structure"
        )
    terms = (
        ("f_N_strain", "strain nucleation", core.strain_nucleation),
        ("f_N_stress", "stress nucleation", core.stress_nucleation),
        ("k_w", "shear damage (k_w)", core.shear_damage),
    )
    for index, card in enumerate(gtn_cards):
        for name, label, compiled in terms:
            if not compiled and getattr(card, name) > 0.0:
                raise ValueError(
                    f"card {index} has {label}, which the compiled behaviour leaves out; "
                    "build the behaviour from a card with it"
                )


def _field_of(value_type, float_ti, n):
    """Field of ``n`` values of a vector/matrix type, or of scalars of ``float_ti``."""
    if hasattr(value_type, "field"):
        return value_type.field(shape=n)
    return ti.field(float_ti, shape=n)


@dataclass(frozen=True)
class GeneralizedGTNCard:
    """Host form of one generalized GTN material card, the input of the palette builder.

    Attributes:
        gtn: validated GTN card.
        criterion_row: the criterion's parameter row (``param_row`` of Hill48 or Yld), or
            ``None`` for a criterion that takes the scalar placeholder (J2, Nixon).
        hardening_row: mapping of the hardening values in the adapter's ``PARAM_NAMES``,
            or ``None`` for a carrier without row support (its values stay compiled in).
        rate_floor: rate floor of the hardening row; ``None`` takes the adapter's default.
        elastic: raw Voigt 6x6 elastic matrix of the matrix material.
        heat_factor: adiabatic heating factor ``QT/(rho cp)``; zero is isothermal.
    """

    gtn: GeneralizedGTNParams
    criterion_row: tuple | None
    hardening_row: Mapping | None
    rate_floor: float | None
    elastic: np.ndarray
    heat_factor: float = 0.0


@ti.data_oriented
class GeneralizedGTNPalette:
    """Independently indexed, validated parameter palettes for one compiled core.

    The core must be built with ``parameter_payload`` enabled. ``gather(gtn_id,
    criterion_id, hardening_id)`` returns the GTN row and the payload. The elastic matrix
    and the heating factor are columns of the GTN (material card) palette and the rate
    floor one of the hardening palette. ``gather`` and ``rotation`` are independent; the
    consumer applies the rotation once.

    The constructor takes a :class:`ConstitutiveParamPalette` of criterion rows;
    :meth:`from_cards` builds a palette with one row of each kind per material card.
    """

    def __init__(
        self,
        core,
        gtn_cards,
        criterion_palette,
        hardening_rows,
        orientation,
        rate_floors=None,
        *,
        elastic=None,
        heat_factors=None,
    ):
        if not isinstance(criterion_palette, ConstitutiveParamPalette):
            raise TypeError("criterion_palette must be ConstitutiveParamPalette")
        if not getattr(core, "parameter_payload", False):
            raise ValueError("core typed parameter_payload mode must be enabled at construction")
        if not getattr(core, "hardening_rows", False):
            raise TypeError(
                "core requires a hardening adapter with palette rows "
                "(GeneralizedPowerLawHardening or a typed GeneralizedCarrierHardening)"
            )
        if criterion_palette.signature.dtype != core.float_ti:
            raise ValueError("criterion palette dtype must equal the core dtype")
        if criterion_palette.criterion_class != core.criterion.name:
            raise ValueError("criterion palette class must equal the core criterion")
        criterion_palette.validate()
        from ticonstit.registry import get as registry_get

        try:
            spec = registry_get("plasticity", criterion_palette.signature.hardening_class)
        except KeyError:
            spec = None
        if spec is not None and spec.cls is not type(core.hardening.carrier):
            raise ValueError("signature.hardening_class does not match the wrapped carrier")
        canonical = ("F", "G", "H", "L", "M", "N")
        if core.criterion.name == "hill48" and tuple(criterion_palette.param_names) != canonical:
            raise ValueError("Hill48 criterion schema must use canonical F/G/H/L/M/N names")
        encoded = [
            core.criterion.encode_palette_row(criterion_palette.resolve_named(i))
            for i in range(criterion_palette.n_rows)
        ]
        self._setup(
            core,
            gtn_cards,
            encoded,
            hardening_rows,
            rate_floors,
            orientation,
            elastic,
            heat_factors,
        )

    @classmethod
    def from_cards(cls, core, cards, orientation=None):
        """Palette with row ``i`` of every kind taken from ``cards[i]``.

        ``cards`` is a non-empty sequence of :class:`GeneralizedGTNCard`; ``orientation``
        defaults to the identity. A card's criterion row is encoded by the core
        criterion's ``encode_palette_row``.
        """
        cards = list(cards)
        if not cards or not all(isinstance(card, GeneralizedGTNCard) for card in cards):
            raise TypeError("cards must be a non-empty sequence of GeneralizedGTNCard")
        if not getattr(core, "parameter_payload", False):
            raise ValueError("core typed parameter_payload mode must be enabled at construction")
        scalar = not hasattr(core.criterion.make_param_type(core.float_ti), "field")
        encoded = []
        for card in cards:
            if scalar:
                if card.criterion_row is not None:
                    raise ValueError(f"criterion {core.criterion.name!r} takes no parameter row")
                encoded.append(0.0)
            elif card.criterion_row is None:
                raise ValueError(f"criterion {core.criterion.name!r} needs a parameter row")
            else:
                encoded.append(core.criterion.encode_palette_row(tuple(card.criterion_row)))
        if core.hardening_rows:
            if any(card.hardening_row is None for card in cards):
                raise ValueError("every card needs a hardening row for this hardening adapter")
            hardening_rows = [dict(card.hardening_row) for card in cards]
            floors = [
                core.hardening.default_floor(core.hardening.make_params(row))
                if card.rate_floor is None
                else card.rate_floor
                for card, row in zip(cards, hardening_rows)
            ]
        else:
            if any(card.hardening_row is not None for card in cards):
                raise ValueError("this hardening carrier has no palette rows")
            hardening_rows, floors = None, None
        palette = cls.__new__(cls)
        palette._setup(
            core,
            [card.gtn for card in cards],
            encoded,
            hardening_rows,
            floors,
            OrientationPalette([np.eye(3)]) if orientation is None else orientation,
            [card.elastic for card in cards],
            [card.heat_factor for card in cards],
        )
        return palette

    def _setup(
        self,
        core,
        gtn_cards,
        encoded_criterion_rows,
        hardening_rows,
        rate_floors,
        orientation,
        elastic,
        heat_factors,
    ):
        if not isinstance(orientation, OrientationPalette):
            raise TypeError("orientation must be OrientationPalette")
        if not gtn_cards or (core.hardening_rows and not hardening_rows):
            raise ValueError("GTN/hardening palettes must be nonempty")
        if not all(isinstance(card, GeneralizedGTNParams) for card in gtn_cards):
            raise TypeError("GTN rows must be validated GeneralizedGTNParams cards")
        npdt = np.float32 if core.float_ti == ti.f32 else np.float64
        gtn = _narrow_checked([c.row() for c in gtn_cards], npdt, "GTN cards")
        # Revalidate physical GTN bounds in the dtype actually used by kernels.
        for row in gtn:
            if not (
                row[0] > 0
                and row[1] >= 0
                and 1 > row[4] > row[3] >= 0
                and 1.0 / row[0] > row[3]
                and row[5] > 0
                and row[3] < row[6] < 1.0 / row[0]
            ):
                raise ValueError("GTN row loses admissibility in selected dtype")
        derived = _narrow_checked(
            [
                [
                    float(row[0]) ** 2,
                    (1.0 / float(row[0]) - float(row[3])) / (float(row[4]) - float(row[3])),
                ]
                for row in gtn
            ],
            npdt,
            "derived GTN constants",
        )
        gtn[:, 2], gtn[:, 5] = derived[:, 0], derived[:, 1]
        n_gtn = len(gtn)
        if elastic is None:
            elastic = [core.C_raw_host] * n_gtn
        if len(elastic) != n_gtn:
            raise ValueError("one elastic matrix is required per GTN row")
        stiffness = _narrow_checked(elastic, npdt, "elastic matrices")
        if stiffness.shape != (n_gtn, 6, 6):
            raise ValueError("elastic matrices must be 6x6 raw Voigt matrices")
        if heat_factors is None:
            heat_factors = [0.0] * n_gtn
        if len(heat_factors) != n_gtn:
            raise ValueError("one heat factor is required per GTN row")
        for value in heat_factors:
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError("heat_factor must be finite and nonnegative")
        for card, value in zip(gtn_cards, heat_factors):
            if float(value) > 0.0 and card.f_N_stress > 0.0:
                # The stress-nucleation peak detector compares chi = S + p across steps at a
                # fixed temperature; heating moves S between steps, so the pair is refused.
                raise ValueError(
                    "Generalized GTN stress nucleation cannot be combined with adiabatic heating"
                )
        _check_compiled_structure(core, gtn_cards, stiffness)
        heat = _narrow_checked([float(v) for v in heat_factors], npdt, "heat factors")
        cp = _narrow_checked(encoded_criterion_rows, npdt, "encoded criterion parameters")
        if core.hardening_rows:
            hrows = [core.hardening.make_params(row) for row in hardening_rows]
            hp = _narrow_checked([row.values for row in hrows], npdt, "hardening parameters")
            # Validate the dtype-narrowed rows, not only the original values.
            for row in hp:
                core.hardening.make_params(dict(zip(core.hardening.PARAM_NAMES, map(float, row))))
            if rate_floors is None:
                rate_floors = [core.hardening.default_floor(row) for row in hrows]
            if len(rate_floors) != len(hrows):
                raise ValueError("one rate floor is required per hardening row")
            for row, floor in zip(hrows, rate_floors):
                core.hardening.validate_floor(row, floor)
            floors = _narrow_checked(rate_floors, npdt, "rate floors")
            for row, floor in zip(hrows, floors):
                core.hardening.validate_floor(row, float(floor))
            hardening_type = ti.types.vector(len(core.hardening.PARAM_NAMES), core.float_ti)
        else:
            # A carrier without rows keeps its compiled values; one placeholder row.
            if hardening_rows is not None or rate_floors is not None:
                raise ValueError("this hardening carrier has no palette rows")
            hp = np.zeros(1, dtype=npdt)
            floors = _narrow_checked([core.rate_floor], npdt, "rate floors")
            hardening_type = core.float_ti
        rotations = _narrow_checked(orientation.R_palette, npdt, "orientation rotations")
        self.core = core
        self.float_ti = core.float_ti
        self.n_gtn, self.n_criterion, self.n_hardening, self.n_orientation = (
            n_gtn,
            len(cp),
            len(hp),
            len(rotations),
        )
        self._gtn_host, self._criterion_host, self._hardening_host, self._floor_host = (
            gtn,
            cp,
            hp,
            floors,
        )
        self._elastic_host, self._heat_host = stiffness, heat
        self._rotation_host = rotations
        for arr in (gtn, cp, hp, floors, stiffness, heat, rotations):
            arr.setflags(write=False)
        criterion_type = core.criterion.make_param_type(core.float_ti)
        elastic_type = ti.types.matrix(6, 6, core.float_ti)
        self.payload_type = ti.types.struct(
            criterion=criterion_type,
            hardening=hardening_type,
            rate_floor=core.float_ti,
            C=elastic_type,
            heat_factor=core.float_ti,
        )
        self.gtn_field = ti.Vector.field(_GTN_ROW_SIZE, core.float_ti, shape=self.n_gtn)
        self.gtn_field.from_numpy(gtn)
        self.criterion_field = _field_of(criterion_type, core.float_ti, self.n_criterion)
        self.criterion_field.from_numpy(cp)
        self.hardening_field = _field_of(hardening_type, core.float_ti, self.n_hardening)
        self.hardening_field.from_numpy(hp)
        self.floor_field = ti.field(core.float_ti, shape=self.n_hardening)
        self.floor_field.from_numpy(floors)
        self.elastic_field = elastic_type.field(shape=self.n_gtn)
        self.elastic_field.from_numpy(stiffness)
        self.heat_field = ti.field(core.float_ti, shape=self.n_gtn)
        self.heat_field.from_numpy(heat)
        self.rotation_field, _unused_location_ids = upload_orientation_fields(
            orientation, core.float_ti
        )

    def validate_ids(self, gtn_ids, criterion_ids, hardening_ids, orient_ids):
        cols = [
            _indices(v, n, name)
            for v, n, name in (
                (gtn_ids, self.n_gtn, "GTN ids"),
                (criterion_ids, self.n_criterion, "criterion ids"),
                (hardening_ids, self.n_hardening, "hardening ids"),
                (orient_ids, self.n_orientation, "orientation ids"),
            )
        ]
        if len({col.shape for col in cols}) != 1:
            raise ValueError("four independent index arrays must have equal shape")
        return np.stack(cols, axis=-1)

    def resolve(self, gtn_id, criterion_id, hardening_id, orient_id):
        ids = self.validate_ids(gtn_id, criterion_id, hardening_id, orient_id)
        g, c, h, o = [int(i) for i in ids]
        return {
            "gtn": self._gtn_host[g].copy(),
            "criterion": self._criterion_host[c].copy(),
            "hardening": self._hardening_host[h].copy(),
            "rate_floor": float(self._floor_host[h]),
            "C": self._elastic_host[g].copy(),
            "heat_factor": float(self._heat_host[g]),
            "rotation": self._rotation_host[o].copy(),
        }

    @ti.func
    def gather(self, gtn_id, criterion_id, hardening_id):
        payload = self.payload_type(
            criterion=self.criterion_field[criterion_id],
            hardening=self.hardening_field[hardening_id],
            rate_floor=self.floor_field[hardening_id],
            C=self.elastic_field[gtn_id],
            heat_factor=self.heat_field[gtn_id],
        )
        return self.gtn_field[gtn_id], payload

    @ti.func
    def rotation(self, orient_id):
        return self.rotation_field[orient_id]

    @ti.func
    def integrate_material(
        self, sigma_n, delta_eps, state_n, dt, yield_scale, gtn_id, criterion_id, hardening_id
    ):
        row, payload = self.gather(gtn_id, criterion_id, hardening_id)
        return self.core.integrate_step_p(
            sigma_n,
            delta_eps,
            state_n,
            dt,
            yield_scale,
            payload,
            row,
            -1,
            ti.cast(-1.0, self.float_ti),
        )


__all__ = [
    "GeneralizedCarrierHardening",
    "GeneralizedGTNCard",
    "GeneralizedGTNPalette",
    "GeneralizedHill48PaletteCriterion",
    "GeneralizedPowerLawHardening",
    "hill_j2_transform",
]

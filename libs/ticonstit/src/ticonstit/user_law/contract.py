"""Host side of the ``UserLaw_v1`` contract: state layout, capabilities, resolution.

Everything here is plain Python and works before ``ti.init()``. A law spec turns the
card blocks (``Elastic``, ``Physical``, ``Law.params``) into a :class:`ResolvedLaw`: the
state layout, the runtime rows the kernel reads, the capabilities and a wave-speed bound.
The device object is built from the resolved law afterwards (``UserLawSpec.build``).

Conventions shared with the device side: Voigt order ``(xx, yy, zz, xy, xz, yz)``,
tensorial shear components, contractions with the metric ``diag(1, 1, 1, 2, 2, 2)``,
stress in Pa.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real

CONTRACT = "UserLaw_v1"

#: Device status codes.
STATUS_CONVERGED = 0
STATUS_RETRY = 1
STATUS_DOMAIN_ERROR = 2
STATUS_NONFINITE = 3
STATUS_NAMES = {
    STATUS_CONVERGED: "converged",
    STATUS_RETRY: "retry",
    STATUS_DOMAIN_ERROR: "domain error",
    STATUS_NONFINITE: "nonfinite",
}

#: Kind -> shape of one state variable.
STATE_KINDS = {"scalar": (), "sym_tensor": (6,)}

#: Allowed (kind, frame, transport) triples. There are no defaults.
ALLOWED_STATE_FRAMES = frozenset(
    {
        ("scalar", "invariant", "none"),
        ("sym_tensor", "spatial", "corotate"),
        ("sym_tensor", "material", "none"),
        ("sym_tensor", "material", "law_owned"),
    }
)

#: Kinematics a law can declare. ``"small"``: the small-strain form ``update`` (every law
#: has it). ``"hencky"``: the large-strain Hencky route of
#: :mod:`ticonstit.user_law.hencky`, which needs a law built on ``J2KinematicLaw``.
KINEMATICS = ("small", "hencky")
PRECISIONS = ("f64",)
TANGENTS = ("none", "consistent")
TANGENT_SYMMETRIES = ("symmetric", "general")

# Physical keys a v1 law accepts; heating is refused because v1 is isothermal.
_PHYSICAL_ACCEPTED = ("rho", "cp")
_PHYSICAL_HEATING = ("taylor_quinney",)

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class UserLawError(ValueError):
    """A law description or card that cannot be used; ``errors`` lists every problem."""

    def __init__(self, subject: str, errors: Sequence[str]) -> None:
        self.subject = subject
        self.errors = tuple(errors)
        lines = "\n".join(f"  - {e}" for e in self.errors)
        super().__init__(f"{subject}: {len(self.errors)} problem(s):\n{lines}")


def _component_count(shape: tuple[int, ...]) -> int:
    count = 1
    for n in shape:
        count *= n
    return count


@dataclass(frozen=True)
class StateVar:
    """One state variable of a law. ``initial`` holds exactly the component count."""

    name: str
    shape: tuple[int, ...]
    kind: str
    frame: str
    transport: str
    initial: tuple[float, ...]
    units: str

    def __post_init__(self) -> None:
        errors = self.problems()
        if errors:
            raise UserLawError(f"state variable {self.name!r}", errors)

    @property
    def size(self) -> int:
        return _component_count(self.shape)

    def problems(self) -> list[str]:
        errors = []
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            errors.append(f"name {self.name!r} is not an identifier")
        shape_ok = isinstance(self.shape, tuple) and all(
            isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in self.shape
        )
        if not shape_ok:
            errors.append(f"shape {self.shape!r} must be a tuple of non-negative ints")
        if self.kind not in STATE_KINDS:
            errors.append(f"kind {self.kind!r} is not one of {sorted(STATE_KINDS)}")
        elif shape_ok and self.shape != STATE_KINDS[self.kind]:
            errors.append(
                f"shape {self.shape!r} does not match kind {self.kind!r} "
                f"(expected {STATE_KINDS[self.kind]!r})"
            )
        if (self.kind, self.frame, self.transport) not in ALLOWED_STATE_FRAMES:
            allowed = sorted(ALLOWED_STATE_FRAMES)
            errors.append(
                f"kind/frame/transport {(self.kind, self.frame, self.transport)!r} "
                f"is not allowed; allowed: {allowed}"
            )
        # The count is checked against the shape, or against the kind when the shape is
        # unusable, so a bad shape never hides a wrong number of initial values.
        expected_shape = self.shape if shape_ok else STATE_KINDS.get(self.kind)
        if not isinstance(self.initial, tuple):
            errors.append("initial must be a tuple of floats")
        else:
            if expected_shape is not None and len(self.initial) != _component_count(expected_shape):
                errors.append(
                    f"initial has {len(self.initial)} value(s), shape {expected_shape!r} "
                    f"needs {_component_count(expected_shape)}"
                )
            for value in self.initial:
                if isinstance(value, bool) or not isinstance(value, Real):
                    errors.append(f"initial value {value!r} is not a real number")
                elif not math.isfinite(float(value)):
                    errors.append(f"initial value {value!r} is not finite")
        if not isinstance(self.units, str):
            errors.append("units must be a string")
        return errors


@dataclass(frozen=True)
class Capabilities:
    """What a law supports. The routes refuse what is not declared here.

    ``tangent = "consistent"``: the built law has ``update_with_tangent``, returning
    ``C_alg = d sigma_{n+1} / d(d_eps)``, the exact derivative of the stress ``update``
    returns with respect to the strain increment, at fixed ``sigma_n``, ``state_n``, ``dt``
    and rows. Raw tensorial Voigt components, like stress and strain: column ``j`` is the
    stress change per unit change of strain component ``j``, a shear column moving both
    off-diagonal entries, so an isotropic elastic shear entry is ``2 G``. The virtual-work
    metric ``M = diag(1, 1, 1, 2, 2, 2)`` is not in ``C_alg``; an assembler applies it once
    (``delta_eps^T M C_alg d_eps``). On an elastic step and on a failure ``C_alg`` is the
    elastic stiffness. ``"none"``: ``update`` only.

    ``tangent_symmetry`` describes ``M C_alg``, the matrix of the bilinear form an
    assembler builds: ``"symmetric"`` if it is symmetric for every input, ``"general"`` if
    it can be non-symmetric for some input. It says nothing about the symmetry of ``C_alg``
    as stored: the elastic ``C`` is symmetric in both senses, while a plastic tangent with a
    symmetric ``M C_alg`` is in general not symmetric as a matrix. ``"general"`` does not
    mean every input gives a non-symmetric ``M C_alg``.

    ``kinematics``: the routes the law runs on, always with ``"small"``. ``"hencky"``
    adds the large-strain Hencky route (:mod:`ticonstit.user_law.hencky`); only laws built
    on ``J2KinematicLaw`` declare it. A route refuses a law that does not declare it.

    ``rate_dependent``: ``dt`` enters the response. Quasi-static routes, which step with
    ``dt = 1``, refuse such a law. ``stiffer_than_elastic``: some response can exceed the
    elastic stiffness, so the stable step of an explicit route, taken from the elastic wave
    speed, would be too large; explicit routes refuse such a law.
    """

    kinematics: tuple[str, ...]
    precisions: tuple[str, ...]
    tangent: str
    tangent_symmetry: str
    rate_dependent: bool
    stiffer_than_elastic: bool = False

    def __post_init__(self) -> None:
        errors = []
        if not self.kinematics or any(k not in KINEMATICS for k in self.kinematics):
            errors.append(
                f"kinematics {self.kinematics!r} must be a non-empty subset of {KINEMATICS}"
            )
        elif "small" not in self.kinematics:
            errors.append(
                f"kinematics {self.kinematics!r} must contain 'small': every law of the "
                "contract has the small-strain update"
            )
        if not self.precisions or any(p not in PRECISIONS for p in self.precisions):
            errors.append(
                f"precisions {self.precisions!r} must be a non-empty subset of {PRECISIONS}"
            )
        if self.tangent not in TANGENTS:
            errors.append(f"tangent {self.tangent!r} is not one of {TANGENTS}")
        if self.tangent_symmetry not in TANGENT_SYMMETRIES:
            errors.append(
                f"tangent_symmetry {self.tangent_symmetry!r} is not one of {TANGENT_SYMMETRIES}"
            )
        if not isinstance(self.rate_dependent, bool):
            errors.append("rate_dependent must be a bool")
        if not isinstance(self.stiffer_than_elastic, bool):
            errors.append("stiffer_than_elastic must be a bool")
        if errors:
            raise UserLawError("capabilities", errors)


@dataclass(frozen=True)
class StateLayout:
    """Flat layout of the state vector: variables in order, with their offsets."""

    variables: tuple[StateVar, ...]
    offsets: tuple[int, ...] = field(init=False)
    size: int = field(init=False)

    def __post_init__(self) -> None:
        names = [v.name for v in self.variables]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise UserLawError("state layout", [f"duplicate state name(s) {duplicates}"])
        if not self.variables:
            raise UserLawError("state layout", ["a law needs at least one state variable"])
        offsets = []
        pos = 0
        for var in self.variables:
            offsets.append(pos)
            pos += var.size
        object.__setattr__(self, "offsets", tuple(offsets))
        object.__setattr__(self, "size", pos)

    def offset(self, name: str) -> int:
        for var, off in zip(self.variables, self.offsets, strict=True):
            if var.name == name:
                return off
        raise KeyError(f"no state variable {name!r}; have {[v.name for v in self.variables]}")

    def initial(self) -> tuple[float, ...]:
        values: list[float] = []
        for var in self.variables:
            values.extend(float(v) for v in var.initial)
        return tuple(values)


@dataclass(frozen=True)
class LawProvenance:
    """Where the code of an installed law came from, as recorded with a run.

    ``files`` maps each file the law uses, and the manifest, to the SHA-256 of the bytes
    that were checked before the law was used.
    """

    target: str
    revision: int
    kind: str
    item: str
    item_version: str
    licence: str
    distribution: str
    distribution_version: str
    generator: str
    generator_version: str
    files: Mapping[str, str]

    def as_dict(self) -> dict[str, object]:
        """Plain values for a JSON file."""
        return {**vars(self), "files": dict(self.files)}


@dataclass(frozen=True)
class ResolvedLaw:
    """A law description resolved against one card.

    ``structure`` is the compile-time key: two resolved laws with equal ``structure`` share
    kernels, whatever their row values. ``elastic_row`` is ``(K, G)`` in Pa; ``law_row``
    holds the law parameters in the order of ``law_row_names``. ``provenance`` is set for
    laws from an installed package and None for the ones ticonstit ships.
    """

    name: str
    version: str
    contract: str
    dtype_name: str
    structure: tuple
    layout: StateLayout
    capabilities: Capabilities
    elastic_row: tuple[float, float]
    law_row: tuple[float, ...]
    law_row_names: tuple[str, ...]
    rho: float
    wave_speed_bound: float
    params: Mapping[str, object]
    provenance: LawProvenance | None = None

    @property
    def state_size(self) -> int:
        return self.layout.size

    def initial_state(self) -> tuple[float, ...]:
        return self.layout.initial()


class UserLawSpec:
    """Base of a law description (``UserLaw_v1``), usable before ``ti.init()``.

    Subclasses set ``name`` and ``version`` and implement ``resolve_params`` (returning
    the structure key, the state layout, the capabilities, the law row and its names, and
    appending every problem to ``errors``) and ``build``.
    """

    contract = CONTRACT
    name: str = ""
    version: str = ""
    provenance: LawProvenance | None = None

    def resolve(self, elastic, physical, params, dtype_name="f64") -> ResolvedLaw:
        """Check the card blocks and return the resolved law; every problem is reported once."""
        errors: list[str] = []
        if dtype_name not in PRECISIONS:
            errors.append(
                f"precision {dtype_name!r} is not supported; this contract supports {PRECISIONS} "
                "(f32 is refused until it is tested per law)"
            )
        K, G = _resolve_elastic(elastic, errors)
        rho = _resolve_physical(physical, errors)
        resolved_params = self.resolve_params(params, errors)
        if resolved_params is None and not errors:
            errors.append("the law parameters could not be resolved")
        if errors:
            raise UserLawError(f"Law {self.name!r}", errors)
        structure, layout, capabilities, law_row, law_row_names, params_out = resolved_params
        if dtype_name not in capabilities.precisions:
            raise UserLawError(
                f"Law {self.name!r}", [f"the law does not declare precision {dtype_name!r}"]
            )
        wave_speed = math.sqrt((K + 4.0 * G / 3.0) / rho)
        if not (math.isfinite(wave_speed) and wave_speed > 0.0):
            raise UserLawError(
                f"Law {self.name!r}",
                [
                    f"the elastic wave speed sqrt((K + 4G/3) / rho) is {wave_speed!r}; "
                    "it must be finite and > 0"
                ],
            )
        return ResolvedLaw(
            name=self.name,
            version=self.version,
            contract=self.contract,
            dtype_name=dtype_name,
            structure=(self.name, self.version, dtype_name, *structure),
            layout=layout,
            capabilities=capabilities,
            elastic_row=(K, G),
            law_row=tuple(law_row),
            law_row_names=tuple(law_row_names),
            rho=rho,
            wave_speed_bound=wave_speed,
            params=params_out,
            provenance=self.provenance,
        )

    def resolve_params(self, params, errors: list[str]):  # pragma: no cover - abstract
        raise NotImplementedError

    def build(self, resolved: ResolvedLaw, ti_type):  # pragma: no cover - abstract
        raise NotImplementedError


def coerce_number(where: str, value, errors: list[str]) -> float | None:
    """Return ``value`` as a finite float, or append a problem and return None.

    Numeric text is accepted, because YAML reads ``200.0e9`` (no exponent sign) as text.
    """
    if isinstance(value, bool):
        errors.append(f"{where} must be a number, not a bool ({value!r})")
        return None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            errors.append(f"{where} must be a number; got the text {value!r}")
            return None
    elif isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError:  # an integer of more than 308 digits
            errors.append(f"{where} must be finite; the integer is outside the range of f64")
            return None
    else:
        errors.append(f"{where} must be a number; got {type(value).__name__} ({value!r})")
        return None
    if not math.isfinite(number):
        errors.append(f"{where} must be finite; got {number!r}")
        return None
    return number


def _resolve_elastic(elastic, errors: list[str]) -> tuple[float, float]:
    if not isinstance(elastic, Mapping):
        errors.append(f"Elastic must be a mapping with E and nu; got {type(elastic).__name__}")
        return math.nan, math.nan
    unknown = sorted(str(k) for k in elastic if k not in ("E", "nu"))
    if unknown:
        errors.append(f"Elastic has unknown key(s) {unknown}; expected E and nu")
    E = nu = None
    for key in ("E", "nu"):
        if key not in elastic:
            errors.append(f"Elastic.{key} is missing")
    if "E" in elastic:
        E = coerce_number("Elastic.E", elastic["E"], errors)
        if E is not None and not E > 0.0:
            errors.append(f"Elastic.E must be > 0; got {E!r}")
            E = None
    if "nu" in elastic:
        nu = coerce_number("Elastic.nu", elastic["nu"], errors)
        if nu is not None and not (-1.0 < nu < 0.5):
            errors.append(f"Elastic.nu must lie in (-1, 0.5); got {nu!r}")
            nu = None
    if E is None or nu is None:
        return math.nan, math.nan
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    # E and nu can each be valid while K or G overflows or underflows.
    ok = True
    for label, value in (("bulk modulus K", K), ("shear modulus G", G)):
        if not (math.isfinite(value) and value > 0.0):
            errors.append(
                f"the {label} from Elastic.E and Elastic.nu is {value!r}; it must be finite and > 0"
            )
            ok = False
    if not ok:
        return math.nan, math.nan
    return K, G


def _resolve_physical(physical, errors: list[str]) -> float:
    if not isinstance(physical, Mapping):
        errors.append(f"Physical must be a mapping with rho; got {type(physical).__name__}")
        return math.nan
    for key in _PHYSICAL_HEATING:
        if physical.get(key) is not None:
            errors.append(
                f"Physical.{key} is refused: this law is isothermal and has no heating "
                "convention for kinematic hardening"
            )
    unknown = sorted(
        str(k) for k in physical if k not in _PHYSICAL_ACCEPTED and k not in _PHYSICAL_HEATING
    )
    if unknown:
        errors.append(
            f"Physical has unknown key(s) {unknown}; accepted: {list(_PHYSICAL_ACCEPTED)}"
        )
    # cp is not used by an isothermal law, but it is checked as tifem checks it (> 0).
    if physical.get("cp") is not None:
        cp = coerce_number("Physical.cp", physical["cp"], errors)
        if cp is not None and not cp > 0.0:
            errors.append(f"Physical.cp must be > 0; got {cp!r}")
    if physical.get("rho") is None:
        errors.append("Physical.rho is missing")
        return math.nan
    rho = coerce_number("Physical.rho", physical["rho"], errors)
    if rho is None:
        return math.nan
    if not rho > 0.0:
        errors.append(f"Physical.rho must be > 0; got {rho!r}")
        return math.nan
    return rho

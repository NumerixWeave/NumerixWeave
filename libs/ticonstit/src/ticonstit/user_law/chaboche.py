"""Chaboche law: Voce radius and zero to four Armstrong-Frederick backstresses.

Card parameters::

    sigma0: 200.0e+6        # Pa, > 0
    Q: 100.0e+6             # Pa, >= 0
    b: 10.0                 # >= 0
    backstress:             # 0 to 4 entries; [] is isotropic hardening alone
      - {C: 60.0e+9, gamma: 600.0}   # C >= 0 Pa, gamma >= 0 (gamma = 0 is Prager)

State: ``p`` then ``X1 .. Xn``, each the deviatoric backstress tensor in Pa; ``p`` alone
without backstresses.

The built law has a consistent tangent (``update_with_tangent``); ``M C_alg`` is not
symmetric on nonproportional paths, hence ``tangent_symmetry = "general"``.
"""

from collections.abc import Mapping

from .contract import (
    Capabilities,
    ResolvedLaw,
    StateLayout,
    StateVar,
    UserLawError,
    UserLawSpec,
    coerce_number,
)

MAX_BACKSTRESSES = 4
_SCALARS = ("sigma0", "Q", "b")
_BACKSTRESS_KEYS = ("C", "gamma")


def chaboche_layout(n_back: int) -> StateLayout:
    """``p`` and ``n_back`` spatial backstress tensors, all starting at zero."""
    variables = [StateVar("p", (), "scalar", "invariant", "none", (0.0,), "1")]
    for i in range(1, n_back + 1):
        variables.append(
            StateVar(f"X{i}", (6,), "sym_tensor", "spatial", "corotate", (0.0,) * 6, "Pa")
        )
    return StateLayout(tuple(variables))


def resolve_backstress(params: Mapping, errors: list[str]) -> list[tuple]:
    """The ``backstress`` list of a card as ``(C, gamma)`` pairs; every problem goes to
    ``errors``, with None in place of a value that cannot be used."""
    pairs: list[tuple[float | None, float | None]] = []
    backstress = params.get("backstress")
    if "backstress" not in params:
        errors.append("Law.params.backstress is missing (a list of 0 to 4 {C, gamma})")
    elif isinstance(backstress, (str, bytes, Mapping)) or not hasattr(backstress, "__iter__"):
        errors.append("Law.params.backstress must be a list of {C, gamma} mappings")
    else:
        entries = list(backstress)
        if len(entries) > MAX_BACKSTRESSES:
            errors.append(
                f"Law.params.backstress has {len(entries)} entries; 0 to "
                f"{MAX_BACKSTRESSES} are supported"
            )
        for i, entry in enumerate(entries, start=1):
            where = f"Law.params.backstress[{i}]"
            if not isinstance(entry, Mapping):
                errors.append(f"{where} must be a mapping with C and gamma")
                pairs.append((None, None))
                continue
            extra = sorted(str(k) for k in entry if k not in _BACKSTRESS_KEYS)
            if extra:
                errors.append(f"{where} has unknown key(s) {extra}; expected C and gamma")
            pair = []
            for key in _BACKSTRESS_KEYS:
                if key not in entry:
                    errors.append(f"{where}.{key} is missing")
                    pair.append(None)
                    continue
                value = coerce_number(f"{where}.{key}", entry[key], errors)
                if value is not None and value < 0.0:
                    errors.append(f"{where}.{key} must be >= 0; got {value!r}")
                pair.append(value)
            pairs.append((pair[0], pair[1]))
    return pairs


def backstress_row(pairs) -> tuple[list[float], list[str], tuple[dict[str, float], ...]]:
    """Row values ``C1, gamma1, ...``, their names, and the list as resolved parameters."""
    row, names = [], []
    for i, (c, g) in enumerate(pairs, start=1):
        row += [c, g]
        names += [f"C{i}", f"gamma{i}"]
    return row, names, tuple({"C": c, "gamma": g} for c, g in pairs)


def backstress_count(layout: StateLayout) -> int:
    """Number of backstresses in a layout made by :func:`chaboche_layout`."""
    return (layout.size - 1) // 6


#: Also the capabilities of a ``hardening/1`` law from an installed package: both are built
#: on ``J2KinematicLaw``, so both run on the large-strain Hencky route.
CHABOCHE_CAPABILITIES = Capabilities(
    kinematics=("small", "hencky"),
    precisions=("f64",),
    tangent="consistent",
    tangent_symmetry="general",
    rate_dependent=False,
)


class ChabocheSpec(UserLawSpec):
    """Host description of the Chaboche law (``UserLaw_v1``)."""

    name = "Chaboche"
    version = "1"

    def resolve_params(self, params, errors):
        if not isinstance(params, Mapping):
            errors.append(f"Law.params must be a mapping; got {type(params).__name__}")
            return None
        known = (*_SCALARS, "backstress")
        unknown = sorted(str(k) for k in params if k not in known)
        if unknown:
            errors.append(f"Law.params has unknown key(s) {unknown}; expected {list(known)}")

        values: dict[str, float | None] = {}
        for key in _SCALARS:
            if key not in params:
                errors.append(f"Law.params.{key} is missing")
                values[key] = None
            else:
                values[key] = coerce_number(f"Law.params.{key}", params[key], errors)
        if values["sigma0"] is not None and not values["sigma0"] > 0.0:
            errors.append(f"Law.params.sigma0 must be > 0; got {values['sigma0']!r}")
        for key in ("Q", "b"):
            if values[key] is not None and values[key] < 0.0:
                errors.append(
                    f"Law.params.{key} must be >= 0; got {values[key]!r} "
                    "(a softening radius is not supported)"
                )

        pairs = resolve_backstress(params, errors)
        n_back = len(pairs)
        if errors:
            return None
        back_row, back_names, back_params = backstress_row(pairs)
        resolved_params = {
            "sigma0": values["sigma0"],
            "Q": values["Q"],
            "b": values["b"],
            "backstress": back_params,
        }
        return (
            ("n_back", n_back),
            chaboche_layout(n_back),
            CHABOCHE_CAPABILITIES,
            [values[key] for key in _SCALARS] + back_row,
            [*_SCALARS, *back_names],
            resolved_params,
        )

    def build(self, resolved: ResolvedLaw, ti_type):
        """Device law for ``resolved``, carrying it (``law.resolved``); needs ``ti.init()``
        with f64 support."""
        import taichi as ti

        from .j2_kinematic import J2KinematicLaw
        from .radius import VoceRadius

        if resolved.name != self.name or resolved.contract != self.contract:
            raise UserLawError(
                f"Law {self.name!r}", [f"resolved law {resolved.name!r} is not {self.name!r}"]
            )
        if ti_type != ti.f64:
            raise UserLawError(
                f"Law {self.name!r}", [f"dtype {ti_type!r} is refused; only f64 is supported"]
            )
        n_back = backstress_count(resolved.layout)
        return J2KinematicLaw(n_back, ti.f64, radius=VoceRadius()).bind(resolved)

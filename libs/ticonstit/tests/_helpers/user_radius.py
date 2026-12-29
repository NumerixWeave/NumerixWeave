"""Hand-written yield radii that plug into ``J2KinematicLaw``, and a law spec to run them.

``SwiftRadius`` is written like a generated hardening law: no arguments, no attributes, one
method. ``KneeRadius`` can be made to break each condition the map tests, by its parameter
values alone. Import after ``ti.init()``.
"""

import taichi as ti

from ticonstit.user_law import Capabilities, UserLawSpec, chaboche_layout
from ticonstit.user_law.j2_kinematic import J2KinematicLaw
from ticonstit.user_law.radius import VoceRadius

from . import chaboche_reference as ref

SWIFT = (200.0e6, 500.0e6, 0.3, 1.0e-3)  # sigma0, K, n, p0


@ti.data_oriented
class SwiftRadius:
    """``R = sigma0 + K ((p + p0)^n - p0^n)``, ``row = (sigma0, K, n, p0)``."""

    @ti.func
    def radius(self, p, row):
        base = p + row[3]
        power = base ** row[2]
        R = row[0] + row[1] * (power - row[3] ** row[2])
        dR = row[1] * row[2] * power / base
        return R, dR


@ti.data_oriented
class KneeRadius:
    """``R = s0 + H p`` up to ``knee``, then slope ``f g`` (two factors, so that finite
    parameters can overflow). ``row = (s0, H, knee, f, g)``."""

    n_params = 5

    @ti.func
    def radius(self, p, row):
        R = row[0] + row[1] * p
        dR = row[1]
        if p > row[2]:
            dR = row[3] * row[4]
            R = row[0] + row[1] * row[2] + dR * (p - row[2])
        return R, dR


@ti.data_oriented
class JumpRadius:
    """``R = s0 + H p``, lower by ``drop`` from ``p = at`` on, while ``dR = H`` everywhere.
    ``row = (s0, H, at, drop)``."""

    @ti.func
    def radius(self, p, row):
        R = row[0] + row[1] * p
        if p >= row[2]:
            R -= row[3]
        return R, row[1]


@ti.data_oriented
class FallingVoce(VoceRadius):
    """A subclass of the shipped radius that breaks its guarantee: slope ``-Q`` for every
    row with ``Q > 0``, although the inherited ``row_ok`` accepts the row."""

    @ti.func
    def radius(self, p, row):
        return row[0] - row[1] * p, -row[1]


def voce_with_replaced_radius():
    """A shipped ``VoceRadius`` whose instance carries another ``radius``."""
    radius = VoceRadius()
    radius.radius = FallingVoce().radius
    return radius


class SwiftCard(ref.Card):
    """Card of the numpy references with a Swift radius in place of Voce."""

    def __init__(self, C=(), gamma=(), E=200.0e9, nu=0.3, swift=SWIFT):
        super().__init__(E, nu, swift[0], 0.0, 0.0, C, gamma)
        self.swift = swift

    def R(self, p):
        s0, K, n, p0 = self.swift
        return s0 + K * ((p + p0) ** n - p0**n)


class RadiusSpec(UserLawSpec):
    """J2 with any radius class (or a function that makes the object). ``params``: ``row`` (radius parameters) and ``backstress``
    (list of ``(C, gamma)``)."""

    version = "1"

    def __init__(self, radius_class, n_radius, p_max=None):
        self.name = radius_class.__name__
        self.radius_class = radius_class
        self.n_radius = n_radius
        self.p_max = p_max

    def resolve_params(self, params, errors):
        pairs = list(params["backstress"])
        row = [float(v) for v in params["row"]]
        names = [f"r{i}" for i in range(len(row))]
        for i, (c, g) in enumerate(pairs, start=1):
            row += [c, g]
            names += [f"C{i}", f"gamma{i}"]
        caps = Capabilities(("small",), ("f64",), "consistent", "general", False)
        structure = ("n_back", len(pairs), "p_max", self.p_max)
        return structure, chaboche_layout(len(pairs)), caps, row, names, dict(params)

    def build(self, resolved, ti_type):
        radius = self.radius_class()
        if self.p_max is not None:
            radius.p_max = self.p_max
        n_back = (resolved.layout.size - 1) // 6
        law = J2KinematicLaw(n_back, ti_type, radius=radius, n_radius=self.n_radius)
        return law.bind(resolved)

    def resolve_row(self, row, C=(), gamma=(), E=200.0e9, nu=0.3):
        params = {"row": row, "backstress": list(zip(C, gamma, strict=True))}
        return self.resolve({"E": E, "nu": nu}, {"rho": 7850.0}, params)

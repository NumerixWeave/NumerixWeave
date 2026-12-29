"""Device side of the ``UserLaw_v1`` contract: the input and result structs, and the base
class of a built law.

Every law of the contract and every route that calls one imports the structs from here,
never from a particular law's module. Import this module after ``ti.init()``: it imports
Taichi, and routes use it only once the runtime exists. The host side
(:mod:`ticonstit.user_law.contract`) does not import it.
"""

import taichi as ti

from .contract import CONTRACT, ResolvedLaw

vec6 = ti.types.vector(6, ti.f64)

#: Input of ``update``: stress at the start of the step, mechanical strain increment, dt.
LawInput = ti.types.struct(sigma_n=vec6, d_eps=vec6, dt=ti.f64)

#: Output of ``update`` and ``correct_trial``. Laws without plasticity leave ``delta_p``,
#: ``d_eps_p`` and ``plastic_work`` at zero.
LawResult = ti.types.struct(
    sigma=vec6,
    status=ti.i32,
    iterations=ti.i32,
    residual=ti.f64,
    delta_p=ti.f64,
    d_eps_p=vec6,
    plastic_work=ti.f64,
)


class UserLaw:
    """Base of a built law: what ``UserLawSpec.build`` returns.

    It carries ``contract``, the ``resolved`` description it was built from (``None`` for a
    law constructed directly, outside a spec) and the size of its rows and state. Subclasses
    are ``ti.data_oriented`` and define the ``ti.func`` ``update``; a law that declares
    ``tangent = "consistent"`` also defines ``update_with_tangent``, returning
    ``(result, state, C_alg)`` with ``C_alg`` a 6x6 f64 matrix (see
    :class:`~ticonstit.user_law.contract.Capabilities` for the convention).
    """

    contract = CONTRACT

    def __init__(self, state_size: int, law_row_size: int) -> None:
        self.state_size = state_size
        self.law_row_size = law_row_size
        self.elastic_row_size = 2
        self.resolved: ResolvedLaw | None = None

    def bind(self, resolved: ResolvedLaw) -> "UserLaw":
        """Attach the resolved description; its sizes must match this law's."""
        if resolved.contract != self.contract:
            raise ValueError(f"resolved contract {resolved.contract!r} is not {self.contract!r}")
        if resolved.state_size != self.state_size or len(resolved.law_row) != self.law_row_size:
            raise ValueError(
                f"resolved law {resolved.name!r} has {resolved.state_size} state values and "
                f"{len(resolved.law_row)} row values; this law expects {self.state_size} "
                f"and {self.law_row_size}"
            )
        self.resolved = resolved
        return self

    def _require_resolved(self) -> ResolvedLaw:
        if self.resolved is None:
            raise AttributeError(
                f"{type(self).__name__} was not built from a resolved law (use spec.build)"
            )
        return self.resolved

    @property
    def wave_speed_bound(self) -> float:
        """``sqrt((K + 4G/3) / rho)`` of the resolved card, in m/s."""
        return self._require_resolved().wave_speed_bound

    @property
    def rho(self) -> float:
        """Density of the resolved card, in kg/m3."""
        return self._require_resolved().rho

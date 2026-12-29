"""Laws with their own state (``UserLaw_v1``). Experimental.

Host side (works before ``ti.init()``): :class:`StateVar`, :class:`Capabilities`,
:class:`UserLawSpec`, :class:`ResolvedLaw`, the status codes and :class:`ChabocheSpec`.
Device side, imported only after ``ti.init()``: the ``LawInput``/``LawResult`` structs and
the built-law base ``UserLaw`` in :mod:`ticonstit.user_law.device`, the J2 law in
:mod:`ticonstit.user_law.j2_kinematic` with its yield radii in
:mod:`ticonstit.user_law.radius`, the tensor operations in :mod:`ticonstit.user_law.ops`,
the large-strain Hencky route of the J2 law in :mod:`ticonstit.user_law.hencky` and the
material-point driver in :mod:`ticonstit.user_law.driver`.

Laws from installed packages are found by :mod:`ticonstit.user_law.packages` when
``registry.get_law`` is asked for a name that is not registered; ``python -m
ticonstit.user_law.check`` checks such a package.

``Chaboche`` is registered in the law bucket of :mod:`ticonstit.registry` at import. The
``Chaboche`` carrier of the ``plasticity`` bucket is a different, older object.
"""

from ..registry import register_law, registered_law_names
from .chaboche import CHABOCHE_CAPABILITIES, ChabocheSpec, chaboche_layout
from .contract import (
    ALLOWED_STATE_FRAMES,
    CONTRACT,
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NAMES,
    STATUS_NONFINITE,
    STATUS_RETRY,
    Capabilities,
    LawProvenance,
    ResolvedLaw,
    StateLayout,
    StateVar,
    UserLawError,
    UserLawSpec,
)

__all__ = [
    "ALLOWED_STATE_FRAMES",
    "CHABOCHE_CAPABILITIES",
    "CONTRACT",
    "STATUS_CONVERGED",
    "STATUS_DOMAIN_ERROR",
    "STATUS_NAMES",
    "STATUS_NONFINITE",
    "STATUS_RETRY",
    "Capabilities",
    "ChabocheSpec",
    "LawProvenance",
    "ResolvedLaw",
    "StateLayout",
    "StateVar",
    "UserLawError",
    "UserLawSpec",
    "chaboche_layout",
]

if ChabocheSpec.name not in registered_law_names():
    register_law(ChabocheSpec())

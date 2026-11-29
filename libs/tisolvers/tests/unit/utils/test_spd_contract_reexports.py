"""Every public path of the SPD contract names resolves to the ``utils.spd_contract``
object, and importing ``tisolvers.linear`` does not import ``tisolvers.eigen``.
"""

import subprocess
import sys

import pytest

from tisolvers.eigen import preconditioners
from tisolvers.linear import chebyshev_semi_iteration
from tisolvers.utils import spd_contract

pytestmark = pytest.mark.unit

NAMES = (
    "SPDQualificationError",
    "SPDContract",
    "qualify_spd_action",
    "attach_spd_preconditioner",
    "DeclaredSPDAction",
    "chebyshev_coefficients",
)


@pytest.mark.parametrize("name", NAMES)
def test_historical_import_paths_are_the_same_object(name):
    canonical = getattr(spd_contract, name)
    for module in (preconditioners, chebyshev_semi_iteration):
        if hasattr(module, name):
            assert getattr(module, name) is canonical
    assert hasattr(preconditioners, name)


def test_chebyshev_coefficients_keep_their_public_path():
    from tisolvers.linear import chebyshev_coefficients

    assert chebyshev_coefficients is spd_contract.chebyshev_coefficients
    assert chebyshev_semi_iteration.chebyshev_coefficients is chebyshev_coefficients


def test_linear_does_not_import_eigen():
    code = (
        "import sys; import tisolvers.linear; "
        "bad = [m for m in sys.modules if m.startswith('tisolvers.eigen')]; "
        "sys.exit(1 if bad else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

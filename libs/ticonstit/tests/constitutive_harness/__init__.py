"""Material-point test harness for ticonstit constitutive laws.

A small, reusable *local test utility* (it lives under ``tests/``, not in the
shipped ``ticonstit`` package) that drives constitutive laws/bricks at a single
material point along prescribed strain paths and records stress + internal-
variable history for assertions.

Public API:

- :class:`MaterialPointDriver` — the strain-controlled driver.
- :class:`StepOutput` — the NumPy-first history container returned by
  :meth:`MaterialPointDriver.run`.
- :func:`uniaxial_cyclic`, :func:`temperature_ramp` — path builders that
  produce driver-compatible strain-increment / temperature arrays.
- :func:`assert_monotonic_iv`, :func:`assert_bounded` — state-variable
  assertion helpers that check a driver-run history and raise
  ``AssertionError`` with a descriptive message on failure.
- :func:`check_tangent` — the finite-difference tangent checker:
  compares a brick's analytical consistent tangent to a central-difference
  Jacobian and returns a ``{passed, max_rel_err, component}`` dict (it does
  not raise on numerical disagreement).

Single-session rule: nothing in this package calls ``ti.init``/``ti.reset``;
the enclosing test process owns exactly one Taichi session (see
``libs/ticonstit/tests/conftest.py``). See :mod:`constitutive_harness.harness` for details.
"""

from .harness import (
    MaterialPointDriver,
    StepOutput,
    assert_bounded,
    assert_monotonic_iv,
    check_tangent,
    temperature_ramp,
    uniaxial_cyclic,
)

__all__ = [
    "MaterialPointDriver",
    "StepOutput",
    "assert_bounded",
    "assert_monotonic_iv",
    "check_tangent",
    "temperature_ramp",
    "uniaxial_cyclic",
]

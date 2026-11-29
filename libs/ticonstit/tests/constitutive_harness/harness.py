"""Material-point driver for the constitutive test harness.

This module provides :class:`MaterialPointDriver`, a NumPy-first driver that
applies a *prescribed strain path* (strain increments) to a registered
law/brick and records the stress and internal-variable (IV) history at every
step. It drives a single material point — one Gauss point, no FE assembly —
from a caller-supplied strain history. (Single-material-point drivers are a
standard constitutive-testing tool; MFront's MTest is one well-known prior
example.)

The module also provides two *path builders* (:func:`uniaxial_cyclic`,
:func:`temperature_ramp`) that produce driver-compatible input arrays, and two
*state-variable assertion helpers* (:func:`assert_monotonic_iv`,
:func:`assert_bounded`) that check the history a driver run produces. Both
groups are pure NumPy and independent of :class:`MaterialPointDriver` itself
(they only agree on array shape conventions).

Single-Taichi-session assumption
--------------------------------
The driver **never** calls ``ti.init()`` or ``ti.reset()`` — not in
``__init__``, not in ``run``, and not inside the step loop. Repeated
init/reset across harness runs is the known tifem teardown gotcha that
destabilizes the Taichi program (``prog == nullptr`` SIGFAULTs). Tests must
initialize Taichi *once* per process (the session-scoped ``ti.init`` in
``libs/ticonstit/tests/conftest.py`` does exactly this) and reuse it. The
driver itself does not even import ``taichi``: it only orchestrates NumPy
history collection around the law's ``integrate`` calls, so it is agnostic to
whether the underlying brick evaluates on CPU/GPU Taichi kernels or in pure
NumPy.

Expected law/brick interface
----------------------------
The driver is duck-typed against an *object-level* law/brick contract (thin
wrappers around the ``@ti.func`` bricks in ``ticonstit.bricks`` expose it). A
conforming law is any object with:

- ``integrate(state, delta_eps, dt, **kwargs) -> (sigma, new_state[, tangent])``
  where

  * ``state`` is a ``dict`` of the material-point state (at minimum the IVs;
    typically also the carried stress the incremental predictor needs),
  * ``delta_eps`` is the Voigt-6 strain *increment* for the step
    (tensorial shear, canonical order ``(xx, yy, zz, xy, xz, yz)``),
  * ``dt`` is the time increment,
  * ``sigma`` is the updated Voigt-6 stress (NumPy-compatible),
  * ``new_state`` is the updated state ``dict`` (same keys as ``state``),
  * ``tangent`` (a 6x6 consistent tangent) is returned **only** when the
    driver passes ``tangent=True`` (see ``run(..., tangent=True)``).

- Optionally ``internal_variables``: a sequence of ``str`` naming the IVs to
  record. If absent, the driver records *every* key present in the initial
  state ``dict``.

- Optionally ``initial_state() -> dict``: the starting state. If absent, the
  caller must pass ``state0`` to :meth:`MaterialPointDriver.run`.

Compatibility note
------------------
The small-strain J2 return map ships as ``@ti.func`` *bricks*
(``ticonstit.bricks.j2_small_strain``), not as an object with an ``integrate``
method; ``integration/constitutive_harness/test_harness_selfcheck.py`` wraps them
in a conforming law object.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

# Voigt dimension for symmetric 2nd-order tensors, canonical NumerixWeave order
# (xx, yy, zz, xy, xz, yz).
_VOIGT_DIM = 6


@runtime_checkable
class MaterialLaw(Protocol):
    """Structural protocol documenting the expected law/brick interface.

    Only :meth:`integrate` is required. ``internal_variables`` and
    ``initial_state`` are optional (see the module docstring). This Protocol
    is documentation/type-hint sugar; the driver duck-types and does not rely
    on ``isinstance`` against it for the optional members (Protocol data
    attributes are invisible to ``dir()``/``hasattr``).
    """

    def integrate(
        self, state: dict[str, Any], delta_eps: np.ndarray, dt: float, **kwargs: Any
    ) -> tuple:  # pragma: no cover - protocol stub
        ...


@dataclass
class StepOutput:
    """History of a driven strain path.

    Attributes:
        sigma_history: stress history, shape ``(N, 6)`` (Voigt, canonical order).
        iv_history: mapping ``name -> ndarray`` of shape ``(N, *iv_shape)``; a
            scalar IV yields ``(N,)``, a Voigt-6 IV yields ``(N, 6)``, etc.
        tangent_history: consistent-tangent history of shape ``(N, 6, 6)`` when
            ``run(..., tangent=True)`` was requested, else ``None``.
    """

    sigma_history: np.ndarray
    iv_history: dict[str, np.ndarray]
    tangent_history: np.ndarray | None = None


class MaterialPointDriver:
    """Applies a prescribed strain path to a law/brick and records history.

    Strain-controlled only (no stress-controlled / mixed-mode paths). See the module docstring for the single-Taichi-session
    assumption and the expected law interface.

    Args:
        law: a conforming law/brick object (see module docstring).
        dt: fixed time increment applied at every step. Must be strictly
            positive.
    """

    def __init__(self, law: MaterialLaw, dt: float = 1.0) -> None:
        if not hasattr(law, "integrate") or not callable(law.integrate):
            raise TypeError(
                "law must expose a callable 'integrate(state, delta_eps, dt, "
                "**kwargs)' method; got "
                f"{type(law).__name__} without one."
            )
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be a finite positive float; got {dt!r}.")
        self.law = law
        self.dt = dt

    # -- helpers ---------------------------------------------------------

    def _resolve_iv_names(self, state0: dict[str, Any]) -> list[str]:
        """Determine which state keys to record as internal variables.

        Prefers the law's declared ``internal_variables``; otherwise records
        every key present in the initial state.
        """
        declared = getattr(self.law, "internal_variables", None)
        if declared is not None:
            names = list(declared)
            missing = [n for n in names if n not in state0]
            if missing:
                raise ValueError(
                    "law.internal_variables declares keys absent from the "
                    f"initial state: {missing}. Present keys: {sorted(state0)}."
                )
            return names
        return list(state0.keys())

    def _resolve_initial_state(self, state0: dict[str, Any] | None) -> dict[str, Any]:
        if state0 is not None:
            return dict(state0)
        initial = getattr(self.law, "initial_state", None)
        if callable(initial):
            produced = initial()
            if not isinstance(produced, dict):
                raise TypeError(
                    f"law.initial_state() must return a dict; got {type(produced).__name__}."
                )
            return dict(produced)
        raise ValueError(
            "No initial state available: pass state0 to run(), or give the law "
            "an initial_state() method."
        )

    @staticmethod
    def _validate_strain_path(strain_path: Any) -> np.ndarray:
        """Coerce and validate the strain-increment path to an ``(N, 6)`` array."""
        arr = np.asarray(strain_path, dtype=np.float64)
        if arr.size == 0:
            # Degenerate empty path: normalize to a (0, 6) array so callers get
            # a well-shaped empty stress history.
            return np.empty((0, _VOIGT_DIM), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != _VOIGT_DIM:
            raise ValueError(
                "strain_path must be an (N, 6) array of Voigt strain increments "
                f"(canonical order xx,yy,zz,xy,xz,yz); got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("strain_path contains non-finite (NaN/Inf) entries.")
        return arr

    # -- main entry point ------------------------------------------------

    def run(
        self,
        strain_path: Any,
        T_path: Sequence[float] | np.ndarray | None = None,
        state0: dict[str, Any] | None = None,
        *,
        tangent: bool = False,
    ) -> StepOutput:
        """Drive ``strain_path`` through the law and collect the history.

        Args:
            strain_path: ``(N, 6)`` array-like of Voigt-6 strain *increments*
                (tensorial shear, canonical order). Each row is one step's
                ``Δε``. An empty path yields empty histories.
            T_path: optional length-``N`` temperature path. When provided, the
                per-step temperature is passed to the law as ``T=...``; the law
                must accept that keyword. When ``None`` the law is called
                without a ``T`` kwarg.
            state0: optional initial state ``dict``. When ``None`` the driver
                calls ``law.initial_state()``.
            tangent: when ``True`` the driver passes ``tangent=True`` to the law
                and expects a 3-tuple ``(sigma, new_state, tangent)``; the
                collected ``StepOutput.tangent_history`` then has shape
                ``(N, 6, 6)``.

        Returns:
            :class:`StepOutput` with ``sigma_history`` ``(N, 6)``,
            ``iv_history`` mapping each declared IV name to an ``(N, *shape)``
            array, and ``tangent_history`` ``(N, 6, 6)`` or ``None``.
        """
        eps_path = self._validate_strain_path(strain_path)
        n_steps = eps_path.shape[0]

        temps: np.ndarray | None = None
        if T_path is not None:
            temps = np.asarray(T_path, dtype=np.float64).reshape(-1)
            if temps.shape[0] != n_steps:
                raise ValueError(
                    f"T_path length {temps.shape[0]} does not match the number "
                    f"of strain steps {n_steps}."
                )

        state = self._resolve_initial_state(state0)
        iv_names = self._resolve_iv_names(state)

        sigma_rows: list[np.ndarray] = []
        iv_rows: dict[str, list[np.ndarray]] = {name: [] for name in iv_names}
        tangent_rows: list[np.ndarray] | None = [] if tangent else None

        for step in range(n_steps):
            delta_eps = eps_path[step]
            kwargs: dict[str, Any] = {}
            if temps is not None:
                kwargs["T"] = float(temps[step])
            if tangent:
                kwargs["tangent"] = True

            result = self.law.integrate(state, delta_eps, self.dt, **kwargs)
            result = tuple(result)
            if tangent:
                if len(result) < 3:
                    raise ValueError(
                        "tangent=True requested but law.integrate returned a "
                        f"{len(result)}-tuple; expected (sigma, new_state, "
                        "tangent)."
                    )
                sigma, new_state, tan = result[0], result[1], result[2]
            else:
                if len(result) < 2:
                    raise ValueError(
                        "law.integrate must return at least (sigma, new_state); "
                        f"got a {len(result)}-tuple."
                    )
                sigma, new_state = result[0], result[1]

            if not isinstance(new_state, dict):
                raise TypeError(
                    "law.integrate must return the updated state as a dict; got "
                    f"{type(new_state).__name__} at step {step}."
                )

            sigma_arr = np.asarray(sigma, dtype=np.float64).reshape(-1)
            if sigma_arr.shape != (_VOIGT_DIM,):
                raise ValueError(
                    f"law.integrate returned stress of shape {sigma_arr.shape} at "
                    f"step {step}; expected a Voigt-6 vector."
                )
            # Copy so a law that reuses/mutates buffers in place cannot corrupt
            # already-recorded history.
            sigma_rows.append(sigma_arr.copy())

            for name in iv_names:
                if name not in new_state:
                    raise ValueError(
                        f"internal variable {name!r} missing from the state "
                        f"returned by law.integrate at step {step}."
                    )
                iv_rows[name].append(np.array(new_state[name], dtype=np.float64))

            if tangent:
                tan_arr = np.asarray(tan, dtype=np.float64)
                if tan_arr.shape != (_VOIGT_DIM, _VOIGT_DIM):
                    raise ValueError(
                        f"law.integrate returned tangent of shape {tan_arr.shape} "
                        f"at step {step}; expected (6, 6)."
                    )
                tangent_rows.append(tan_arr.copy())  # type: ignore[union-attr]

            state = new_state

        return StepOutput(
            sigma_history=_stack_history(sigma_rows, (_VOIGT_DIM,)),
            iv_history={name: _stack_history(rows, ()) for name, rows in iv_rows.items()},
            tangent_history=(
                _stack_history(tangent_rows, (_VOIGT_DIM, _VOIGT_DIM))
                if tangent_rows is not None
                else None
            ),
        )


def _stack_history(rows: list[np.ndarray], empty_trailing: tuple[int, ...]) -> np.ndarray:
    """Stack per-step records into an ``(N, *trailing)`` array.

    For an empty path (``N == 0``) the trailing shape is unknown for IVs, so we
    fall back to the caller-supplied ``empty_trailing`` (``()`` for IVs, the
    known Voigt shape for stress/tangent).
    """
    if rows:
        return np.stack(rows, axis=0)
    return np.empty((0, *empty_trailing), dtype=np.float64)


# ---------------------------------------------------------------------------
# Path builders
# ---------------------------------------------------------------------------


def uniaxial_cyclic(amplitude: float, n_cycles: int, steps_per_half: int) -> np.ndarray:
    """Build a triangular uniaxial-cyclic strain-*increment* path in ε_11.

    Produces an ``(N, 6)`` array of Voigt-6 strain **increments** (matching
    the :meth:`MaterialPointDriver.run` contract: each row is the ``Δε``
    applied that step, not an absolute strain) whose running cumulative sum
    (``np.cumsum(path, axis=0)``) traces a triangular wave in ``ε_11``, zero
    elsewhere.

    The wave is built from ``2 * n_cycles`` half-cycles of ``steps_per_half``
    steps each, alternating peak targets ``+amplitude, -amplitude,
    +amplitude, ...`` starting from the unstrained state (``ε_11 = 0``):

    - Half-cycle 1: ``0 -> +amplitude`` (the initial approach to the first
      peak; magnitude ``amplitude``, half the range of later half-cycles).
    - Half-cycle 2: ``+amplitude -> -amplitude`` (crosses zero on the way
      down: the wave revisits ``ε_11 = 0`` at the midpoint of every
      descending/ascending half-cycle, not just at the two endpoints).
    - Half-cycle ``2k+1``/``2k+2`` (``k >= 1``): ``-amplitude -> +amplitude``
      / ``+amplitude -> -amplitude``, full-range reversals.

    Each half-cycle's constant per-step increment is computed as
    ``(target - level) / steps_per_half`` where ``level`` is the cumulative
    value at the start of that half-cycle, so the cumulative sum lands
    exactly on ``+amplitude`` / ``-amplitude`` at the end of every half-cycle
    regardless of whether it is the special first (half-range) half-cycle or
    a later (full-range) one.

    Args:
        amplitude: peak ε_11 strain magnitude (the wave oscillates within
            ``[-amplitude, +amplitude]``). Must be finite; may be negative
            (that simply flips which half-cycles hit which sign) but zero
            degenerates to an all-zero path.
        n_cycles: number of full cycles (a full cycle == one ascending +
            one descending half-cycle). Must be a positive integer.
        steps_per_half: number of steps in each half-cycle. Must be a
            positive integer.

    Returns:
        ``(2 * n_cycles * steps_per_half, 6)`` float64 array of strain
        increments; only column 0 (ε_11) is non-zero.

    Raises:
        ValueError: if ``n_cycles`` or ``steps_per_half`` is not a positive
            integer (an inexact float, e.g. ``2.5``, is rejected rather than
            silently truncated), or ``amplitude`` is not finite.
    """
    if not np.isfinite(amplitude):
        raise ValueError(f"amplitude must be finite; got {amplitude!r}.")
    # Guard finiteness before int(): int(inf) raises OverflowError (not a
    # ValueError, so it would escape the documented contract) and int(nan)
    # raises a cryptic message — reject both as a clean ValueError here.
    if not np.isfinite(n_cycles):
        raise ValueError(f"n_cycles must be a positive integer; got {n_cycles!r}.")
    n_cycles_int = int(n_cycles)
    if n_cycles_int != n_cycles or n_cycles_int <= 0:
        raise ValueError(f"n_cycles must be a positive integer; got {n_cycles!r}.")
    n_cycles = n_cycles_int
    if not np.isfinite(steps_per_half):
        raise ValueError(f"steps_per_half must be a positive integer; got {steps_per_half!r}.")
    steps_per_half_int = int(steps_per_half)
    if steps_per_half_int != steps_per_half or steps_per_half_int <= 0:
        raise ValueError(f"steps_per_half must be a positive integer; got {steps_per_half!r}.")
    steps_per_half = steps_per_half_int

    amplitude = float(amplitude)
    n_halves = 2 * n_cycles
    n_steps = n_halves * steps_per_half
    path = np.zeros((n_steps, _VOIGT_DIM), dtype=np.float64)

    level = 0.0
    row = 0
    for half in range(n_halves):
        target = amplitude if half % 2 == 0 else -amplitude
        step_incr = (target - level) / steps_per_half
        path[row : row + steps_per_half, 0] = step_incr
        row += steps_per_half
        level = target

    return path


def temperature_ramp(T_start: float, T_end: float, n_steps: int) -> np.ndarray:
    """Build a linear temperature path compatible with ``MaterialPointDriver.run``.

    Args:
        T_start: temperature at the first step.
        T_end: temperature at the last step.
        n_steps: number of steps in the path (must match the number of rows
            in the strain path passed to the same ``run()`` call). Must be
            ``>= 2`` so both endpoints are distinct samples of the ramp.

    Returns:
        ``(n_steps,)`` float64 array with ``T[0] == T_start`` and
        ``T[-1] == T_end``, linearly interpolated in between.

    Raises:
        ValueError: if ``n_steps < 2`` or is not an exact integer (an
            inexact float, e.g. ``2.5``, is rejected rather than silently
            truncated), or ``T_start``/``T_end`` is not finite.
    """
    if not (np.isfinite(T_start) and np.isfinite(T_end)):
        raise ValueError(
            f"T_start and T_end must be finite; got T_start={T_start!r}, T_end={T_end!r}."
        )
    if not np.isfinite(n_steps):
        raise ValueError(
            f"n_steps must be an integer >= 2 (a ramp needs two distinct "
            f"endpoints); got {n_steps!r}."
        )
    n_steps_int = int(n_steps)
    if n_steps_int != n_steps or n_steps_int < 2:
        raise ValueError(
            f"n_steps must be an integer >= 2 (a ramp needs two distinct "
            f"endpoints); got {n_steps!r}."
        )
    return np.linspace(float(T_start), float(T_end), n_steps_int, dtype=np.float64)


# ---------------------------------------------------------------------------
# State-variable assertion helpers
# ---------------------------------------------------------------------------


def _resolve_iv_array(history: StepOutput | dict[str, np.ndarray], key: str) -> np.ndarray:
    """Pull the named internal-variable array out of a driver history.

    Accepts either a :class:`StepOutput` (in which case ``key`` is looked up
    in its ``iv_history`` mapping) or a bare ``dict[str, ndarray]`` shaped
    like ``StepOutput.iv_history`` (convenient for synthetic unit tests that
    do not want to construct a full driver run).
    """
    if isinstance(history, StepOutput):
        mapping = history.iv_history
    elif isinstance(history, dict):
        mapping = history
    else:
        raise TypeError(
            "history must be a StepOutput or a dict[str, ndarray] of IV "
            f"histories (StepOutput.iv_history shape); got {type(history).__name__}."
        )
    if key not in mapping:
        raise KeyError(
            f"internal variable {key!r} not found in history; available keys: {sorted(mapping)}."
        )
    return np.asarray(mapping[key], dtype=np.float64)


def _check_all_finite(values: np.ndarray, key: str) -> None:
    """Fail loud if ``values`` contains any NaN/Inf.

    Both assertion helpers below compare ``values`` against bounds with
    ``<``/``>``, and NumPy comparisons against NaN are *always* ``False`` —
    so an unguarded NaN would silently satisfy "not decreasing" or "in
    bounds" instead of failing. This project's constitutive bricks have
    produced exactly this silent-NaN-passes-every-comparison failure mode
    before, so the assertion helpers check finiteness explicitly rather than
    relying on comparison operators to do it implicitly.
    """
    if np.all(np.isfinite(values)):
        return
    bad_positions = np.argwhere(~np.isfinite(values)).tolist()
    raise AssertionError(
        f"internal variable {key!r} contains non-finite (NaN/Inf) values at "
        f"position(s) {bad_positions}; refusing to evaluate the assertion on "
        "non-finite data."
    )


def assert_monotonic_iv(
    history: StepOutput | dict[str, np.ndarray],
    key: str,
) -> None:
    """Assert that a scalar internal variable is monotonically non-decreasing.

    Typical use: ``assert_monotonic_iv(out, "peeq")`` checks that accumulated
    equivalent plastic strain never decreases (elastic-step plateaus are
    allowed).

    Args:
        history: a :class:`StepOutput` or ``dict[str, ndarray]`` (see
            :func:`_resolve_iv_array`).
        key: name of the internal variable to check; must map to a 1-D
            ``(N,)`` array (scalar IV, one value per step).

    Raises:
        AssertionError: on the first decrease, naming the offending step
            index/indices and the values involved. Also raised (rather than
            silently passing) if the history contains any NaN/Inf, since those
            defeat the ``<`` comparison the check relies on.
        ValueError: if the resolved array is not 1-D (scalar-per-step).
    """
    values = _resolve_iv_array(history, key)
    if values.ndim != 1:
        raise ValueError(
            f"assert_monotonic_iv requires a scalar (1-D) internal variable; "
            f"{key!r} has shape {values.shape}. Reduce it (e.g. a norm) before "
            "checking monotonicity."
        )
    _check_all_finite(values, key)
    if values.shape[0] < 2:
        return  # trivially monotonic with 0 or 1 samples

    diffs = np.diff(values)
    if np.any(diffs < 0.0):
        bad_idx = np.nonzero(diffs < 0.0)[0]
        first = bad_idx[0]
        raise AssertionError(
            f"internal variable {key!r} is not monotonically non-decreasing: "
            f"violation at step {first} -> {first + 1} "
            f"({values[first]!r} -> {values[first + 1]!r}); "
            f"{bad_idx.size} violating step(s) total: {bad_idx.tolist()}."
        )


def assert_bounded(
    history: StepOutput | dict[str, np.ndarray],
    key: str,
    lo: float,
    hi: float,
) -> None:
    """Assert that an internal variable stays within ``[lo, hi]`` for all steps.

    Typical use: ``assert_bounded(out, "damage", 0.0, 1.0)`` checks a damage
    variable never leaves its physical range.

    Args:
        history: a :class:`StepOutput` or ``dict[str, ndarray]`` (see
            :func:`_resolve_iv_array`).
        key: name of the internal variable to check; any shape (checked
            elementwise).
        lo: inclusive lower bound.
        hi: inclusive upper bound.

    Raises:
        AssertionError: naming the offending step index/indices and values.
            Also raised (rather than silently passing) if the history
            contains any NaN/Inf, since those defeat the ``<``/``>``
            comparisons the check relies on.
        ValueError: if ``lo > hi``.
    """
    if lo > hi:
        raise ValueError(f"lo must be <= hi; got lo={lo!r}, hi={hi!r}.")

    values = _resolve_iv_array(history, key)
    _check_all_finite(values, key)
    out_of_bounds = (values < lo) | (values > hi)
    if np.any(out_of_bounds):
        # Report step indices (axis 0) that contain at least one violation.
        bad_steps = sorted(set(np.nonzero(out_of_bounds)[0].tolist()))
        first_step = bad_steps[0]
        raise AssertionError(
            f"internal variable {key!r} left bounds [{lo}, {hi}]: first "
            f"violation at step {first_step} (value(s) {values[first_step]!r}); "
            f"{len(bad_steps)} violating step(s) total: {bad_steps}."
        )


# ---------------------------------------------------------------------------
# Finite-difference tangent checker
# ---------------------------------------------------------------------------


def _copy_state(state: dict[str, Any]) -> dict[str, Any]:
    """Return an independent copy of a material-point state ``dict``.

    :func:`check_tangent` integrates the *same* ``state_n`` many times (once per
    ``±h`` FD perturbation, once for the analytical tangent). A brick that
    mutates its input state in place (some do — see the ``MutatingBrick`` driver
    test) would otherwise let earlier perturbations poison later ones. Each
    ``integrate`` call therefore gets a fresh copy: NumPy arrays are ``.copy()``d
    (fast, common case) and everything else is ``deepcopy``d.
    """
    out: dict[str, Any] = {}
    for k, v in state.items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)
    return out


def _coerce_tangent(mat: Any, what: str) -> np.ndarray:
    """Coerce ``mat`` to a ``(6, 6)`` float64 tangent or raise ``ValueError``."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (_VOIGT_DIM, _VOIGT_DIM):
        raise ValueError(
            f"{what} must be a ({_VOIGT_DIM}, {_VOIGT_DIM}) tangent; got shape {arr.shape}."
        )
    return arr


def _resolve_law_and_dt(driver_or_law: Any) -> tuple[Any, float]:
    """Unpack the (law, dt) pair from either a driver or a bare law.

    ``check_tangent`` accepts a :class:`MaterialPointDriver` (from which the law
    and its ``dt`` are taken) or a raw law object (``dt`` is ``1.0``).
    """
    if isinstance(driver_or_law, MaterialPointDriver):
        law = driver_or_law.law
        run_dt = driver_or_law.dt
    else:
        law = driver_or_law
        run_dt = 1.0
    if not hasattr(law, "integrate") or not callable(law.integrate):
        raise TypeError(
            "check_tangent needs a MaterialPointDriver or a law exposing a "
            f"callable 'integrate(state, delta_eps, dt, **kwargs)'; got "
            f"{type(driver_or_law).__name__}."
        )
    if not np.isfinite(run_dt) or run_dt <= 0.0:
        raise ValueError(f"dt must be a finite positive float; got {run_dt!r}.")
    return law, run_dt


def _integrate_stress(
    law: Any,
    state_n: dict[str, Any],
    delta_eps: np.ndarray,
    dt: float,
    integrate_kwargs: dict[str, Any],
) -> np.ndarray:
    """Integrate one step from a *fresh copy* of ``state_n`` and return σ (Voigt-6)."""
    result = tuple(law.integrate(_copy_state(state_n), delta_eps.copy(), dt, **integrate_kwargs))
    if len(result) < 1:
        raise ValueError("law.integrate returned an empty result (no stress).")
    sigma = np.asarray(result[0], dtype=np.float64).reshape(-1)
    if sigma.shape != (_VOIGT_DIM,):
        raise ValueError(
            f"law.integrate returned stress of shape {sigma.shape}; expected a "
            f"Voigt-{_VOIGT_DIM} vector."
        )
    return sigma


def _analytical_tangent(
    law: Any,
    state_n: dict[str, Any],
    deps_base: np.ndarray,
    dt: float,
    integrate_kwargs: dict[str, Any],
) -> np.ndarray:
    """Obtain the brick's analytical consistent tangent at ``(state_n, deps_base)``.

    Resolution order:

    1. If the law exposes a callable ``consistent_tangent`` it is preferred and
       called as ``consistent_tangent(state, delta_eps, dt, **integrate_kwargs)``
       (the harness-wide positional convention shared with ``integrate``). Any
       forwarded kwargs — e.g. ``T=`` for a thermo brick — reach it too, so the
       analytical tangent is evaluated at the *same* thermodynamic conditions as
       the FD path (otherwise a temperature-dependent tangent would spuriously
       disagree with the FD Jacobian and report ``passed=False``).
    2. Otherwise the tangent is derived from
       ``integrate(..., tangent=True)``'s third return value. This is the path
       the small-strain J2 brick adapter uses (it ships an ``integrate`` that returns a
       tangent, not a separate ``consistent_tangent`` method).
    """
    ct = getattr(law, "consistent_tangent", None)
    if callable(ct):
        return _coerce_tangent(
            ct(_copy_state(state_n), deps_base.copy(), dt, **integrate_kwargs),
            "consistent_tangent",
        )
    result = tuple(
        law.integrate(_copy_state(state_n), deps_base.copy(), dt, tangent=True, **integrate_kwargs)
    )
    if len(result) < 3:
        raise ValueError(
            "check_tangent could not obtain an analytical tangent: the law has "
            "no consistent_tangent(state, delta_eps, dt) method and "
            "integrate(..., tangent=True) returned a "
            f"{len(result)}-tuple (expected (sigma, new_state, tangent))."
        )
    return _coerce_tangent(result[2], "integrate(..., tangent=True) tangent")


def _argmax_component(arr: np.ndarray) -> tuple[int, int]:
    """Index ``(i, j)`` of the argmax entry of a 6x6 discrepancy array.

    Callers pass the *tolerance-scaled* violation ratio on the normal path (so
    the reported entry is the one that actually trips the ``np.allclose`` gate,
    not merely the largest absolute discrepancy on the stiffest entry), and the
    raw ``|C_ana - C_FD|`` on the fail-loud path. ``np.argmax`` treats NaN as
    the maximum, so on a non-finite input this deliberately points at the first
    offending (NaN/Inf) entry rather than a silent ``(0, 0)``.
    """
    i, j = np.unravel_index(int(np.argmax(arr)), arr.shape)
    return (int(i), int(j))


def check_tangent(
    driver_or_law: Any,
    state_n: dict[str, Any],
    deps_base: Any,
    h: float = 1e-7,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-10,
    **integrate_kwargs: Any,
) -> dict[str, Any]:
    """Compare a brick's analytical consistent tangent to a finite-difference one.

    The consistent tangent :math:`C = \\partial\\sigma / \\partial(\\Delta\\varepsilon)`
    at the material point ``state_n`` for a base strain increment ``deps_base``
    is compared against a **central-difference** Jacobian: for each Voigt
    component ``j`` the increment is perturbed by ``±h·e_j`` and

    .. math:: C^{FD}_{:,j} = \\frac{\\sigma(\\Delta\\varepsilon + h e_j)
              - \\sigma(\\Delta\\varepsilon - h e_j)}{2h}.

    The default ``h = 1e-7`` is tuned for ``ti.f64`` (stiff-plasticity tangents
    may want it larger — hence configurable).

    Args:
        driver_or_law: a :class:`MaterialPointDriver` (its ``law``/``dt`` are
            used) or a bare conforming law object.
        state_n: the material-point state to linearize about. It is never
            mutated — each integration runs on a fresh copy (see
            :func:`_copy_state`).
        deps_base: Voigt-6 base strain *increment* the tangent linearizes
            about. Must be finite.
        h: FD perturbation step (finite, positive).
        rtol, atol: passed to ``np.allclose(C_analytical, C_FD, rtol, atol)``,
            which decides ``passed``. ``rtol=1e-5`` is the f32-level FD
            tolerance.
        **integrate_kwargs: forwarded verbatim to every ``law.integrate`` call
            (e.g. ``T=...`` for a thermo brick), so the tangent is evaluated at
            the same thermodynamic conditions as the step it linearizes.

    Returns:
        ``{"passed": bool, "max_rel_err": float, "component": (i, j)}``.
        ``max_rel_err`` is ``rtol · max_ij(viol_ij)`` where
        ``viol_ij = |C_ana - C_FD|_ij / (atol + rtol·|C_FD|_ij)`` is the
        per-entry tolerance-violation ratio ``np.allclose`` uses — so ``passed``
        holds iff ``max_rel_err <= rtol``. ``component`` is the ``(i, j)`` of the
        largest ``viol`` (the entry that most nearly/actually trips the gate),
        deliberately **not** merely the largest absolute discrepancy — on a
        badly-scaled tangent the latter would finger FD cancellation noise on the
        stiffest entry instead of the entry that fails the tolerance. The checker
        **does not raise on numerical disagreement** — the caller decides
        pass/fail. It *does* raise ``TypeError``/``ValueError`` for structural
        misuse (no integrate, unobtainable/mis-shaped tangent, bad
        ``deps_base``/``h``).

    Fail-loud finiteness guard:
        If either the analytical or the FD tangent contains any non-finite
        (NaN/Inf) entry, ``passed`` is ``False`` and ``max_rel_err`` is ``inf``.
        Finiteness is tested with :func:`numpy.isfinite` — **never** ``x == x``,
        which is dead under fast-math and lets NaN wrong answers pass silently.
    """
    law, run_dt = _resolve_law_and_dt(driver_or_law)

    deps = np.asarray(deps_base, dtype=np.float64).reshape(-1)
    if deps.shape != (_VOIGT_DIM,):
        raise ValueError(
            f"deps_base must be a Voigt-{_VOIGT_DIM} increment; got shape "
            f"{np.asarray(deps_base).shape}."
        )
    if not np.all(np.isfinite(deps)):
        raise ValueError("deps_base contains non-finite (NaN/Inf) entries.")
    h = float(h)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError(f"h must be a finite positive step; got {h!r}.")

    # Analytical consistent tangent at (state_n, deps_base).
    c_ana = _analytical_tangent(law, state_n, deps, run_dt, integrate_kwargs)

    # Central-difference FD Jacobian: column j == dσ / d(Δε_j).
    c_fd = np.empty((_VOIGT_DIM, _VOIGT_DIM), dtype=np.float64)
    for j in range(_VOIGT_DIM):
        dep_plus = deps.copy()
        dep_plus[j] += h
        dep_minus = deps.copy()
        dep_minus[j] -= h
        sigma_plus = _integrate_stress(law, state_n, dep_plus, run_dt, integrate_kwargs)
        sigma_minus = _integrate_stress(law, state_n, dep_minus, run_dt, integrate_kwargs)
        c_fd[:, j] = (sigma_plus - sigma_minus) / (2.0 * h)

    abs_diff = np.abs(c_ana - c_fd)

    # Fail-loud finiteness guard. Use
    # np.isfinite, NOT x == x (dead under fast_math): a non-finite analytical OR
    # FD tangent must fail, not slip through np.allclose/comparison as a "pass".
    # Here `component` comes from the raw |ΔC| so it fingers the offending
    # NaN/Inf entry (np.argmax treats NaN as the max).
    tangents_finite = bool(np.all(np.isfinite(c_ana)) and np.all(np.isfinite(c_fd)))
    if not tangents_finite:
        return {
            "passed": False,
            "max_rel_err": float("inf"),
            "component": _argmax_component(abs_diff),
        }

    # Per-entry tolerance-violation ratio, using the SAME denominator as
    # np.allclose(rtol, atol): `viol_ij <= 1` everywhere  <=>  passed. The atol
    # floor keeps a structurally-zero FD entry (viol = |c_ana|/atol) finite and
    # meaningful instead of a 0/0. Deriving `component` and `max_rel_err` from
    # this ratio — not the raw |ΔC| — keeps them consistent with the pass/fail
    # gate: a large-but-relatively-tiny discrepancy on the stiffest entry no
    # longer masquerades as "worst" over the entry that actually trips passed.
    viol = abs_diff / (atol + rtol * np.abs(c_fd))
    component = _argmax_component(viol)
    max_rel_err = float(rtol * np.max(viol))

    # Guard the reduced scalar too (abs < 1e300, not x == x): a huge (finite)
    # tangent can overflow the ratio; fail loud rather than return a bad float.
    if not (abs(max_rel_err) < 1e300):
        return {"passed": False, "max_rel_err": float("inf"), "component": component}

    # `passed` is taken from np.allclose; by construction it is
    # exactly equivalent to `max_rel_err <= rtol` (same abs_diff, same
    # atol + rtol|c_fd| denominator), so the scalar and the verdict never
    # disagree.
    passed = bool(np.allclose(c_ana, c_fd, rtol=rtol, atol=atol))
    return {"passed": passed, "max_rel_err": max_rel_err, "component": component}

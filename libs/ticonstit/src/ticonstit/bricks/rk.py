"""Classical RK4 step for smooth material-point ODEs ``ẏ = rhs(y, t, ctx)``.

Entry points: :func:`rk4_step`, plus the return-map guard :func:`mark_return_map`,
:func:`is_return_map`, :func:`assert_smooth_rhs`. Only for laws continuous in ``y``;
an explicit step across a yield-surface kink is wrong, so a marked ``rhs`` fails
at compile time in :func:`rk4_step` and on the host in :func:`assert_smooth_rhs`.
"""

import taichi as ti

_RETURN_MAP_MARKER = "is_return_map"


def mark_return_map(fn):
    """Set ``fn.is_return_map = True`` and return ``fn``; usable as a decorator.

    Apply it below ``@ti.func`` if the decorated object rejects attributes.

    Raises:
        TypeError: if ``fn`` rejects the attribute, so the guard cannot silently fail open.
    """
    try:
        setattr(fn, _RETURN_MAP_MARKER, True)
    except (AttributeError, TypeError) as exc:
        raise TypeError(
            f"mark_return_map: cannot flag {fn!r} as a return map — it rejects "
            "attribute assignment, so the RK4 guardrail cannot mark (and thus "
            "cannot protect) it. Mark the undecorated @ti.func callable instead."
        ) from exc
    return fn


def is_return_map(fn) -> bool:
    """Return ``True`` iff ``fn`` was flagged by :func:`mark_return_map`."""
    return bool(getattr(fn, _RETURN_MAP_MARKER, False))


def assert_smooth_rhs(rhs) -> None:
    """Host-side check before launching a kernel that feeds ``rhs`` to :func:`rk4_step`.

    Raises:
        ValueError: if ``rhs`` is marked as an active-yield return map.
    """
    if is_return_map(rhs):
        raise ValueError(
            "rk4_step: rhs is marked as an active-yield return map "
            "(is_return_map=True) — RK4 is for SMOOTH laws only (creep without "
            "active yield, smooth damage kinetics, internal-variable ODEs). A "
            "return map is discontinuous at the yield surface, and an explicit "
            "RK stepper marched across that kink gives quantitatively wrong "
            "results. Use the implicit Newton bricks (j2_small_strain / "
            "implicit_local) for return maps, never rk4_step."
        )


# Classical RK4 tableau: c = (0, 1/2, 1/2, 1), b = (1, 2, 2, 1)/6.
_RK4_C_MID = 0.5
_RK4_B_SIXTH = 1.0 / 6.0


@ti.func
def rk4_step(y, t, dt, rhs: ti.template(), ctx: ti.template()):
    """Return ``y + dt·(k1 + 2k2 + 2k3 + k4)/6`` for ``ẏ = rhs(y, t, ctx)``.

    ``y`` may be a ``ti.f64`` scalar or a small ``ti.Matrix``/``ti.Vector``; the
    result has the same shape. ``rhs`` must be a pure ``@ti.func`` returning ``ẏ``;
    ``ctx`` is passed through unchanged.
    """
    # rhs is a template, so its marker attribute is readable at trace time.
    ti.static_assert(
        not ti.static(getattr(rhs, "is_return_map", False)),
        "rk4_step: rhs is marked as an active-yield return map — RK4 is for "
        "SMOOTH laws only (creep, smooth damage, internal-variable ODEs). Use the "
        "implicit Newton bricks (j2_small_strain / implicit_local) for return "
        "maps.",
    )

    k1 = rhs(y, t, ctx)
    k2 = rhs(y + _RK4_C_MID * dt * k1, t + _RK4_C_MID * dt, ctx)
    k3 = rhs(y + _RK4_C_MID * dt * k2, t + _RK4_C_MID * dt, ctx)
    k4 = rhs(y + dt * k3, t + dt, ctx)

    return y + _RK4_B_SIXTH * dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

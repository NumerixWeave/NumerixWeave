"""Taichi kernel for the explicit forward-Euler phase-field damage sweep.

Imported lazily (after ``ti.init()``). This module must not use
``from __future__ import annotations``: string annotations break
``ti.template()`` resolution at kernel extraction.
"""

import taichi as ti

from tisolvers.utils.reductions import finite_as


def forward_euler_damage_kernel(
    phi,
    phi0,
    R,
    mass_phi,
    dt,
    *,
    trial_failure=None,
    partial_support=False,
):
    """Launch one damage sweep, optionally latching a rejected trial."""
    if partial_support and trial_failure is None:
        raise ValueError("Partial phase support needs a checked forward-Euler sweep")
    _forward_euler_damage_kernel(
        phi, phi0, R, mass_phi, dt, trial_failure, trial_failure is not None, partial_support
    )


@ti.kernel
def _forward_euler_damage_kernel(
    phi: ti.template(),
    phi0: ti.template(),
    R: ti.template(),
    mass_phi: ti.template(),
    dt: ti.f64,
    trial_failure: ti.template(),
    checked: ti.template(),
    partial_support: ti.template(),
):
    """Forward-Euler nodal damage sweep with irreversibility and ``[0, 1]`` clamp.

    ``phi <- max(phi0 - dt * R / mass_phi, phi0)``. The MINUS sign is
    load-bearing: ``R = +dPi/dphi``. ``mass_phi`` is the strictly positive
    lumped damage mass on phase support. A zero-capacity node must keep zero phase and residual.

    See lesson L20261112-6nbc.
    """
    for n in phi:
        capacity = mass_phi[n]
        if ti.static(partial_support):
            if capacity == 0.0:
                current, previous, residual = phi[n], phi0[n], R[n]
                if not (
                    finite_as(current, ti.f64)
                    and finite_as(previous, ti.f64)
                    and finite_as(residual, ti.f64)
                    and current == 0.0
                    and previous == 0.0
                    and residual == 0.0
                ):
                    ti.atomic_max(trial_failure[None], 1)
                continue
            if not (capacity > 0.0 and finite_as(capacity, ti.f64)):
                ti.atomic_max(trial_failure[None], 1)
                continue
        new_phi = phi0[n] - dt * (R[n] / capacity)
        if ti.static(checked):
            if not (finite_as(R[n], ti.f64) and finite_as(new_phi, ti.f64)):
                ti.atomic_max(trial_failure[None], 1)
                continue
        new_phi = ti.max(new_phi, phi0[n])
        new_phi = ti.min(ti.max(new_phi, 0.0), 1.0)
        phi[n] = new_phi

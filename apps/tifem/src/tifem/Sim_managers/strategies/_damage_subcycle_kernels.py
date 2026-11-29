"""Device reductions for the forward-Euler damage sub-sweeps (``ExplicitForwardEulerPFFStrategy``).

The sub-sweeps of one mechanical step run without host reads. After them these kernels gather
what the host needs into one small vector, read once per mechanical step: per driver, the
largest reaction tangent ``K2`` seen by any sub-sweep and the largest nodal damage increase
over the step.

Imported lazily (after ``ti.init()``). This module must not use
``from __future__ import annotations``: string annotations break ``ti.template()`` resolution.
"""

import taichi as ti

# Nodes per serial chunk of the maximum reduction. One atomic per node on a single scalar
# serialises the threads (~9 ms for 1e5 nodes on a 24-core CPU); one per chunk does not.
_CHUNK = 256


@ti.kernel
def store_reaction_max(stats: ti.template(), slot: ti.i32, reaction_max: ti.template()):
    """``stats[slot] = reaction_max[0]``: the tangent maximum ``PF_R`` reduced over the step."""
    stats[slot] = ti.cast(reaction_max[0], ti.f64)


@ti.kernel
def store_max_increase(
    stats: ti.template(), slot: ti.i32, phi: ti.template(), phi_start: ti.template()
):
    """``stats[slot] = max(0, max_n (phi[n] - phi_start[n]))`` over all nodes of a 1-D field."""
    stats[slot] = 0.0
    n = phi.shape[0]
    for chunk in range((n + _CHUNK - 1) // _CHUNK):
        largest = 0.0
        for node in range(chunk * _CHUNK, ti.min(n, (chunk + 1) * _CHUNK)):
            largest = ti.max(largest, ti.cast(phi[node] - phi_start[node], ti.f64))
        ti.atomic_max(stats[slot], largest)

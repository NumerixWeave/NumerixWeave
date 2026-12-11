"""``damage.erosion.mode: delete`` (the default) is bitwise the erosion route before the mode existed.

The breathing 1 x 1 x 6 column of the erosion tests, its end element and one interior element
driven to phi = 1 after 40 steps and eroded, runs 100 more steps on one CPU thread for every
volumetric mode. The sha256 prefixes of the end state equal the digests recorded from the tree
before ``mode`` existed (commit 9cfa60b4d, the same config without the key), re-recorded only
for the numerical fixes named at ``_DIGESTS``. Floating-point
results depend on the platform and the Taichi/LLVM build, so the digests are keyed by them;
elsewhere the test skips.
"""

from __future__ import annotations

import hashlib
import platform

import numpy as np
import pytest
from _helpers.erosion_bar import (
    MODES,
    H,
    bar_manager,
    damage_element_nodes,
    run_steps,
    set_velocity,
)

_NZ = 6
_ERODE = (0, 3)
_FIELDS = ("Displacement", "Velocity", "Stress", "Mass", "Phi", "Phi_shear")

# (system, machine, taichi version) -> mode -> field -> sha256 prefix, recorded at 9cfa60b4d.
# Re-recorded when the corotational TL route started handing the return map the unrotated
# midpoint rate (lesson L20261114-0qf7): over the 140 steps Stress moves by 1.1e-4 (hourglass)
# to 5.7e-4 (hex20) of its maximum, Velocity by 9e-5 to 2.3e-3, Displacement by 7e-6 to 1.3e-3,
# Phi by round-off (<= 6e-15); Mass and Phi_shear are unchanged. The hex20 entry was re-recorded
# when HEX20 started evaluating the phase-field reaction at the nodes (the residual became the
# gradient of one lumped energy): Phi moves by 3.2e-4, Stress by 5.9e-6 of its maximum, Velocity
# by 4.1e-6, Displacement by 3.8e-7; Phi stays in [0, 1], Mass and Phi_shear are unchanged.
_DIGESTS: dict[tuple[str, str, str], dict[str, dict[str, str]]] = {
    ("Darwin", "arm64", "1.7.4"): {
        "standard": {
            "Displacement": "8df8f52f8bc85cfd",
            "Velocity": "876dbb35fd0f7472",
            "Stress": "c4a62db1a785a319",
            "Mass": "6c6a38858423337e",
            "Phi": "7759d2aac6f51c6e",
            "Phi_shear": "be1af9884fa3b2ce",
        },
        "fbar": {
            "Displacement": "46c58e2e0e37c71a",
            "Velocity": "40f7b4dcbaf51a0a",
            "Stress": "22bc2f3118eacc1f",
            "Mass": "6c6a38858423337e",
            "Phi": "eb026ed02427438f",
            "Phi_shear": "be1af9884fa3b2ce",
        },
        "hourglass": {
            "Displacement": "36591f5d56b4bd8d",
            "Velocity": "6f8463910df350ea",
            "Stress": "862d1db85f20f696",
            "Mass": "f95dee3aee221f58",
            "Phi": "8b57d6a82ef4b6b5",
            "Phi_shear": "be1af9884fa3b2ce",
        },
        "hex20": {
            "Displacement": "8896eddf6e587e38",
            "Velocity": "3fb2a6873c1b18e9",
            "Stress": "be55d9dbf9f3c041",
            "Mass": "843b88ffda1cb88c",
            "Phi": "f4dab8fc5b3839d9",
            "Phi_shear": "4a54b51cb445ec89",
        },
    },
}


def _end_state_digest(mode: str, tmp_path) -> dict[str, str]:
    erosion = {"enabled": True, "field": "spall", "phi_threshold": 0.99, "log_interval": 20}
    _mgr, strategy, sim = bar_manager(mode, _NZ, tmp_path, erosion, threads=1)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    L = _NZ * H
    v = np.zeros_like(X)
    v[:, 2] = 20.0 * np.cos(np.pi * X[:, 2] / L)
    v[:, 0] = 4.0 * (X[:, 2] / L - 0.5)
    set_velocity(strategy, sim, v, erosion=True)
    run_steps(strategy, 0, 40)
    damage_element_nodes(sim, _ERODE)
    run_steps(strategy, 40, 100)
    assert len(strategy._erosion.events) == 1
    return {
        name: hashlib.sha256(
            np.ascontiguousarray(getattr(sim, name).to_numpy()).tobytes()
        ).hexdigest()[:16]
        for name in _FIELDS
    }


@pytest.mark.parametrize("mode", MODES)
def test_delete_mode_is_bitwise_the_erosion_route_before_the_mode(mode, tmp_path):
    import taichi as ti

    key = (platform.system(), platform.machine(), ".".join(map(str, ti.__version__)))
    if key not in _DIGESTS:
        pytest.skip(f"no erosion digest recorded for {key}")
    assert _end_state_digest(mode, tmp_path) == _DIGESTS[key][mode]

"""Regenerate ``golden/yarn_fiber_pure_e3.npz`` (run by hand, never collected).

Replays the load sequence of
``test_damage_channels.py::TestFiberChannelInfrastructure::
test_pure_yarn_fiber_golden_is_reproduced_bit_for_bit`` and writes every array
it asserts. Rerun when the solver knobs of ``fiber_channel_deck.damage_cfg``
change, then run the golden test to confirm the capture.

Usage (from the repo root, same env as the test suite):

    TI_BACKEND=cpu python \
        apps/tifft/tests/integration/domains/_capture_damage_channels_goldens.py
"""

import gc
import os
import sys
from pathlib import Path

import numpy as np
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

HERE = Path(__file__).resolve().parent

# the deck builders live in the suite-wide helper dir (the tifft conftest puts
# it on sys.path for pytest runs)
_HELPERS = HERE.parents[1] / "_helpers"
if str(_HELPERS) not in sys.path:
    sys.path.insert(0, str(_HELPERS))


def capture_pure_yarn_fiber() -> dict[str, np.ndarray]:
    import yarn_cohesive_deck as yarn
    from fiber_channel_deck import build_fiber_bridge

    bridge = build_fiber_bridge()
    sd = bridge._sim_data
    fibers = [c for c in bridge.damage_channels if getattr(c, "kind", "") == "fiber"]
    rec1 = fibers[0].record
    a = rec1.axis_unit
    n = fibers[0].participants[0].yarn_cohesive.normal_unit
    rng = np.random.default_rng(7)
    loads = [
        2.0e-3 * np.outer(a, a),
        2.0e-3 * np.outer(a, a) + 6.0e-4 * (np.outer(a, n) + np.outer(n, a)),
        -1.0e-3 * np.outer(a, a) + 8.0e-4 * np.outer(n, n),
    ]
    out: dict[str, np.ndarray] = {}
    for s, eps in enumerate(loads):
        bridge.begin_load_step_transaction()
        bridge.snapshot_damage_prev_for_load_step()
        yarn.set_uniform_strain(sd, eps)
        dmg = np.clip(0.2 * rng.random(sd.damage.shape[0]), 0.0, 0.9)
        out[f"step{s}/damage"] = dmg
        sd.damage.from_numpy(dmg)
        bridge.update_history_for_domain()
        sec = bridge.solve_secondary_damage_channels(s)
        sd.Calc_Stress(sd.res1, sd.res2)
        out[f"step{s}/stress"] = yarn.as_numpy(sd.res1)
        out[f"step{s}/History"] = sd.History.to_numpy()
        out[f"step{s}/max_abs"] = np.float64(sec["max_abs"])
        for ch in fibers:
            for name, f in ch.record.transaction_fields:
                out[f"step{s}/{ch.name}/{name}"] = f.to_numpy()
            ch.scatter_to_full()
            out[f"step{s}/{ch.name}/damage_full"] = ch.record.damage_full.to_numpy()
        for dom in yarn.yarn_domains(bridge):
            for name, f in dom.yarn_cohesive.transaction_fields:
                if not name.startswith("fiber."):
                    out[f"step{s}/yarn{dom.mat_id}/{name}"] = f.to_numpy()
        bridge.commit_load_step_transaction()
    return out


def main() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    out_path = HERE / "golden" / "yarn_fiber_pure_e3.npz"
    data = capture_pure_yarn_fiber()
    np.savez(out_path, **data)
    print(f"wrote {out_path} ({len(data)} arrays)")


if __name__ == "__main__":
    main()

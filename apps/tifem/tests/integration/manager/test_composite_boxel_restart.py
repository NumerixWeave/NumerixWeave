"""Restart of a composite-boxel run from a checkpoint: bitwise continuation and named refusals.

Specimen: phases 0 (TI ply at 0 deg) | 1 (same ply at 90 deg) | 2 (isotropic) along a 6-element
column, interface (0, 1) with the weak Chen card and (1, 2) with a stronger one. The path loads
the weak plane into softening, unloads and reloads, so the continuation depends on the committed
interface damage and local unknowns, which a restart must restore.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import (
    WEAK,
    column_labels,
    composite_deck,
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig

MID = {"t0n": 45.0e6, "t0t": 45.0e6, "GIc": 200.0, "GIIc": 200.0, "eta_shape": 0.99}
N_STEPS = 8
RESTART_STEP = 4
NINETY = {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": np.pi / 2}


def _ti_voigt():
    E1, E2, nu12, nu23, G12 = 150.0e9, 20.0e9, 0.3, 0.4, 5.0e9
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = S[4, 4] = 1 / G12
    S[5, 5] = 2 * (1 + nu23) / E2
    return np.linalg.inv(S).tolist()


def _deck(root: Path, out: str, restart: dict, *, mid=MID, ninety=NINETY):
    cfg = composite_deck(
        root,
        phases=(0, 1, 2),
        moduli={0: 100.0e9, 1: 100.0e9, 2: 70.0e9},
        nu=0.25,
        dirichlet=uniaxial_strain_bcs(
            {
                "type": "tabular",
                "table": [[0.0, 0.0], [0.5, 5.0e-6], [0.75, 2.0e-6], [1.0, 6.0e-6]],
            }
        ),
        n_steps=N_STEPS,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    for phase in (0, 1):
        cfg["materials"][phase]["Elastic"] = {
            "model": "anisotropic",
            "C_voigt": _ti_voigt(),
            "rho": 1000.0,
        }
    cfg["materials"][1]["orientation"] = {"palette": [ninety]}
    cfg["composite_boxel"]["interface"] = [dict(WEAK, pair=[0, 1]), dict(mid, pair=[1, 2])]
    cfg["output"]["directory"] = str(root / out)
    cfg["restart"] = restart
    return cfg


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _outputs(out_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    return {
        step.name: {p.stem: np.load(p) for p in sorted(step.glob("*.npy"))}
        for step in sorted(out_dir.glob("step_*"))
    }


@pytest.fixture
def column(tmp_path):
    labels = column_labels(6, 2.75)
    labels[18:] = 2
    write_specimen(tmp_path, labels)
    return tmp_path


def test_restart_continues_bitwise_and_refuses_changed_laws_by_name(
    column, fresh_taichi_cpu_runtime_per_test
):
    """N steps with checkpoints; a restart at step 4 reproduces steps 5-7 bit for bit."""
    ckpt = column / "checkpoints"
    full = _manager(
        _deck(
            column,
            "full",
            {"checkpoint_frequency": 1, "checkpoint_directory": str(ckpt), "keep_last": N_STEPS},
        )
    )
    full.run()
    reference = _outputs(column / "full")
    assert len(reference) == N_STEPS
    # The weak plane softened before the checkpoint and unloads after it.
    z_ckpt = reference[f"step_{RESTART_STEP:08d}"]["interface_z"]
    assert z_ckpt[2].min() > 0.0 and z_ckpt[4].max() == 0.0

    with np.load(ckpt / f"step_{RESTART_STEP:08d}" / "fields.npz") as archive:
        saved = {name: archive[name] for name in archive.files}
    (weak,) = [i for i in full.strategy._mech_op.composite_integrators if i.binding.region == 4]
    assert saved["composite_interface_pair_0_1_z"].shape == (weak.n_points,)
    assert saved["composite_interface_pair_0_1_q"].shape == (weak.n_points, 6)
    assert saved["composite_interface_pair_0_1_z"].min() > 0.0
    assert saved["composite_interface_pair_1_2_z"].max() == 0.0

    restart = {"restart_from": str(ckpt), "restart_step": RESTART_STEP}
    resumed = _manager(_deck(column, "resumed", dict(restart)))
    resumed.run()
    continued = _outputs(column / "resumed")
    assert sorted(continued) == [f"step_{s:08d}" for s in range(RESTART_STEP + 1, N_STEPS)]
    for step, arrays in continued.items():
        assert arrays.keys() == reference[step].keys()
        for name, array in arrays.items():
            np.testing.assert_array_equal(array, reference[step][name], err_msg=f"{step} {name}")
    np.testing.assert_array_equal(
        [i.accepted_damage() for i in resumed.strategy._mech_op.composite_integrators],
        [i.accepted_damage() for i in full.strategy._mech_op.composite_integrators],
    )

    shutil.rmtree(column / "resumed")
    stronger = dict(MID, GIc=250.0)
    refusals = [
        ({"mid": stronger}, r"pair \[1, 2\]: the Chen interface card differs"),
        ({"ninety": dict(NINETY, angle=np.pi / 3)}, "phase 1: the orientation differs"),
    ]
    for changes, reason in refusals:
        manager = _manager(_deck(column, "refused", dict(restart), **changes))
        with pytest.raises((ValueError, RuntimeError), match=f"composite-boxel mismatch: {reason}"):
            manager.run()


def test_a_changed_phase_stiffness_is_refused_by_name(tmp_path):
    from tifem.Sim_managers.strategies._composite_checkpoint import identity_mismatch

    pair = {
        "plus_phase": 0,
        "region": 4,
        "gauss_points": 8,
        "original_element_ids": "a",
        "geometry": "g",
        "chen_card": "c",
    }
    saved = {
        "pairs": {"0_1": pair},
        "phases": {"0": {"stiffness": "s0", "orientation": "r0"}, "1": {"stiffness": "s1"}},
    }
    current = {"pairs": {"0_1": dict(pair)}, "phases": {**saved["phases"], "1": {"stiffness": "x"}}}
    assert identity_mismatch(saved, saved) is None
    assert identity_mismatch(saved, current) == "phase 1: the elastic stiffness differs"
    moved = {**current, "pairs": {"0_1": dict(pair, geometry="h")}}
    assert identity_mismatch(saved, moved) == (
        "pair [0, 1]: the geometry (plus fraction, normal or cut area) differs"
    )
    assert "phase pairs differ" in identity_mismatch(saved, {**saved, "pairs": {}})
    assert "has no composite-boxel" in identity_mismatch(None, saved)

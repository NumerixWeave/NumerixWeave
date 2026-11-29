"""tifem (FEM) against tifft (FFT) on one laminate with a Chen (2021) cohesive interface.

Specimen: six 1 mm cells along x, phase 0 (E0 = 100 GPa) up to x = 2.75 mm and phase 1
(E1 = 40 GPa) beyond, nu = 0, so cell 2 is a composite boxel cut at c = 0.75 by a plane normal
to x. tifem runs it as a 6 x 1 x 1 HEX8 column under uniaxial strain (rollers on all lateral
faces, end displacement ``U``); tifft runs the same voxels as a periodic 6 x 1 x 1 grid
(``composite_boxel_bundle`` from the same label image, ``mechanical_scheme: rotated``,
``nyquist: native``) under the macroscopic strain ``eps_xx = U / (6 h)``, other components 0.
Both read the identical ``composite_boxel.interface`` card. The path loads three steps past the
interface strength (steps 1-7) and then unloads (steps 8-10).

Compared at every step: the homogenised stress along the stacking direction, the interface
damage and the normal opening of the cut cell.

Why the two must agree to solver tolerance: for a one-dimensional laminate whose plane is
normal to the stacking direction, the exact solution has a piecewise-constant strain and a
uniform sigma_xx, which both discretisations represent exactly (the HEX8 column has a linear
displacement per element; the rotated FFT scheme with native Nyquist handling reproduces the
series laminate). The FEM-against-FFT discretisation error is therefore zero, and the difference
is set by the solver tolerances: tifft's CG (rtol 1e-12), tifem's Newton-Krylov (rtol 1e-10) and
the two local surface-jump solves (traction residual below 1e-10 t0). An oblique plane, where
the two discretisations do differ, is NOT covered by this check.
"""

from __future__ import annotations

import gc
import glob
import sys
from pathlib import Path

import numpy as np
import pytest

ti = pytest.importorskip("taichi")
pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "apps" / "tifem" / "tests"))

from _helpers.composite_boxel_column import (
    BLOCK,
    WEAK,
    H,
    column_labels,
    composite_deck,
    uniaxial_strain_bcs,
    write_specimen,
)

N = 6
CUT = 2.75
E0, E1 = 100.0e9, 40.0e9
N_STEPS = 10
# End displacement (m): peak near U = 3.33e-6 (t = 0.47); three steps past it, three unloading.
TABLE = [[0.0, 0.0], [0.7, 5.0e-6], [1.0, 3.0e-6]]
UNLOAD = 7  # steps 1-7 load, 8-10 unload


def _reset():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, offline_cache=False)


def _tifem_run(directory: Path) -> list[dict]:
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    write_specimen(directory, column_labels(N, CUT))
    raw = composite_deck(
        directory,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": TABLE}),
        n_steps=N_STEPS,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    UnifiedSimManager(config=SimConfig(**raw)).run()
    rows = []
    for step in sorted(glob.glob(str(directory / "out" / "step_*"))):
        load = {p.stem: np.load(p) for p in Path(step).glob("*.npy")}
        rows.append(
            {
                "sigma_xx": float(load["stress"][..., 0].mean()),
                "z": float(load["interface_z"][2].mean()),
                "s_n": float(load["interface_s"][2, :, 0].mean()),
            }
        )
    return rows


def _write_bundle(directory: Path) -> dict:
    from tiprpo.pre.microstructure.composite_boxel_mesh import composite_boxel_geometry

    labels = column_labels(N, CUT)
    np.savez(directory / "labels.npz", phases=labels.astype(np.int32))
    geom = composite_boxel_geometry(labels, BLOCK, H)
    vf = geom.grid("phase_fractions")[..., 0]
    nrm = geom.grid("normal")
    cm = np.zeros(vf.shape, np.uint8)
    cm[vf > 1 - 0.5 / BLOCK] = 1
    cm[(vf > 1e-6) & (vf < 1 - 1e-6)] = 2
    with h5py.File(directory / "combo_0_to_1.h5", "w") as f:
        g = f.create_group("combi")
        g["vol_frac"] = vf.transpose(2, 1, 0)
        g["normal"] = nrm.transpose(2, 1, 0, 3)
        g["normal_classic"] = nrm.transpose(2, 1, 0, 3)
        g["combimat"] = cm.transpose(2, 1, 0)
    return {
        "type": "composite_boxel_bundle",
        "params": {
            "phase_ids": [0, 1, 2, 3],
            "fine_phase_labels": {
                "path": str(directory / "labels.npz"),
                "dataset": "phases",
                "axis_order": "xyz",
            },
            "block_shape": [BLOCK] * 3,
            "pair_results": [
                {"plus_phase": 0, "minus_phase": 1, "path": str(directory / "combo_0_to_1.h5")}
            ],
        },
    }


def _tifft_run(directory: Path) -> list[dict]:
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    voigt = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
    strain_table = [[t, u / (N * H)] for t, u in TABLE]
    deck = {
        "name": "lam",
        "allow_experimental": True,
        "grid": {"dims": [N, 1, 1], "spacing": H},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [
            {"id": i, "type": "Elastic", "Elastic": {"E": e, "nu": 0.0, "rho": 1.0}}
            for i, e in enumerate((E0, E1, 50.0e9, 60.0e9))
        ],
        "microstructure": _write_bundle(directory),
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": f,
                    "value": {"type": "tabular", "table": strain_table} if f == "eps_xx" else 0.0,
                }
                for f in voigt
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": N_STEPS, "dt": 1.0 / N_STEPS},
            "fft": {"backend": "pytorch", "mechanical_scheme": "rotated", "nyquist": "native"},
            "mechanical": {
                "type": "implicit_stag",
                "linear_solver": "cg",
                "rtol": 1e-12,
                "maxiter": 400,
            },
        },
        # The identical interface card (tifem's composite_deck uses WEAK too).
        "composite_boxel": {"interface": dict(WEAK)},
        "output": {
            "directory": str(directory / "out"),
            "format": "npz",
            "fields": ["stress", "interface_z", "interface_s"],
        },
    }
    UnifiedSimManager(config=SimConfig.model_validate(deck)).run()
    rows = []
    # StepResult.fields hold live fields; read the per-step snapshots instead.
    for snapshot in sorted(glob.glob(str(directory / "out" / "lam_t*.npz"))):
        data = np.load(snapshot)
        rows.append(
            {
                "sigma_xx": float(data["stress"][..., 0, 0].mean()),
                "z": float(np.asarray(data["interface_z"])[2].mean()),
                "s_n": float(np.asarray(data["interface_s"])[2, ..., 0].mean()),
            }
        )
    return rows


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Both runs once per module: (tifem rows, tifft rows), one row per step."""
    root = tmp_path_factory.mktemp("laminate")
    (root / "fem").mkdir()
    (root / "fft").mkdir()
    _reset()
    fem = _tifem_run(root / "fem")
    _reset()
    fft = _tifft_run(root / "fft")
    gc.collect()
    ti.reset()
    assert len(fem) == len(fft) == N_STEPS
    return fem, fft


def _differences(fem, fft):
    """Largest step difference of stress (/ t0), damage, and normal opening (/ s0)."""
    t0 = WEAK["t0n"]
    s0 = t0 / (t0**2 / (2.0 * (1.0 - WEAK["eta_shape"]) * WEAK["GIc"]))
    pairs = list(zip(fem, fft, strict=True))
    return (
        max(abs(a["sigma_xx"] - b["sigma_xx"]) for a, b in pairs) / t0,
        max(abs(a["z"] - b["z"]) for a, b in pairs),
        max(abs(a["s_n"] - b["s_n"]) for a, b in pairs) / s0,
    )


#: Bound on every difference: the local-solve traction tolerance (1e-10 t0), the loosest of
#: the solver tolerances; the discretisation error is zero (see the module docstring).
TOL = 1.0e-10


@pytest.mark.slow
def test_loading_through_softening_agrees(runs):
    fem, fft = (rows[:UNLOAD] for rows in runs)
    z = [row["z"] for row in fem]
    assert z[3] == 0.0 and np.all(np.diff(z[3:]) > 0) and z[-1] > 0.98, z  # three softening steps
    d_sigma, d_z, d_s = _differences(fem, fft)
    # Measured: stress 8.7e-15 t0, damage 1.1e-15, opening 4.2e-13 s0 (s0 = 6.7e-8 m).
    assert d_sigma < TOL, (d_sigma, fem, fft)
    assert d_z < TOL, (d_z, fem, fft)
    assert d_s < TOL, (d_s, fem, fft)


@pytest.mark.slow
def test_unloading_agrees(runs):
    fem, fft = (rows[UNLOAD - 1 :] for rows in runs)
    z = [row["z"] for row in fem]
    assert z[0] == z[-1] > 0.98, z  # damage held while unloading
    d_sigma, d_z, d_s = _differences(fem, fft)
    # Measured (steps 7-10): stress 8.7e-15 t0, damage 1.1e-16, opening 4.3e-13 s0.
    assert d_sigma < TOL, (d_sigma, fem, fft)
    assert d_z < TOL, (d_z, fem, fft)
    assert d_s < TOL, (d_s, fem, fft)

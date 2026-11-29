"""Demo 25 (Zhang et al. 2023 Fig. 6): OFHC plate-impact spall with the Mie-Grueneisen EOS.

The shipped config (experiment A3 of Zhang 2021b: flyer 0.42 mm at 246 m/s onto a 0.82 mm
target, symmetric) runs on the demo's own column mesh at h = 4 um (b/h = 2.05) to 0.45 us and
must show the 1-D plate-impact physics of the EOS route:

* Hugoniot: the target's longitudinal stress behind the shock is rho0 U_s u_p with
  u_p = V/2 and U_s = C0 + S1 u_p (4.50 GPa, the elastic bulk would give ~4.3 GPa) and the
  free surface is reached at L / U_s;
* free-surface velocity plateau at V (symmetric impact);
* spall plane at the depth t_f from the free surface (z = L - t_f) and a pullback whose
  acoustic spall strength rho0 C0 dv / 2 lies near the measured 1.3 GPa;
* damage finite, in [0, 1] and irreversible.
"""

from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO_DIR = _REPO_ROOT / "examples" / "fem" / "demos" / "25_zhang2023_plate_impact_spall"

_RHO0, _C0, _S1 = 8924.0, 3910.0, 1.51
_V = 246.0
_U_P = 0.5 * _V
_U_S = _C0 + _S1 * _U_P
_T_F, _L = 0.42e-3, 0.82e-3
_H = 4.0e-6
_T_END = 0.45e-6
_T_SHOCK = 0.1e-6  # the shock is half-way through the target


def _gen_mesh():
    spec = importlib.util.spec_from_file_location("gen_mesh_25", _DEMO_DIR / "gen_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo25_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import meshio
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp = tmp_path_factory.mktemp("demo25")
    mesh_path = tmp / "a3_h4um.inp"
    _gen_mesh().write(mesh_path, _H)
    raw = yaml.safe_load((_DEMO_DIR / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(mesh_path)
    raw["solver"]["time"]["total"] = _T_END
    raw["output"]["directory"] = str(tmp / "out")
    raw["output"]["time_interval"] = 1.0  # no frame inside the window

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    config = SimConfig(**raw)
    manager = UnifiedSimManager(config=config)
    sets = meshio.read(mesh_path).point_sets
    free = np.asarray(sets["free_face"], dtype=np.int64)
    z = manager.position.to_numpy()[:, 2]

    rec: dict[str, Any] = {"t": [], "v": [], "phi": [], "sigma_zz": None}
    original = manager.strategy._step

    def step():
        result = original()
        if result.step % 5 == 0:
            rec["t"].append(result.time)
            rec["v"].append(float(manager.Velocity.to_numpy()[free, 2].mean()))
            rec["phi"].append(manager.Phi.to_numpy().copy())
        if rec["sigma_zz"] is None and result.time >= _T_SHOCK:
            rec["sigma_zz"] = manager.Stress.to_numpy()[..., 2].copy()
            rec["E_int"] = manager.E_int_eos.to_numpy().copy()
        return result

    manager.strategy._step = step
    manager.run()
    yield {
        "config": config,
        "z": z,
        "t": np.asarray(rec["t"]),
        "v": np.asarray(rec["v"]),
        "phi": np.asarray(rec["phi"]),
        "sigma_zz": rec["sigma_zz"],
        "E_int": rec["E_int"],
        "strategy": manager.strategy,
    }
    gc.collect()


class TestDemo25ZhangPlateImpact:
    def test_config_is_the_paper_model(self) -> None:
        from tifem.Sim_managers.config.schema import SimConfig

        cfg = SimConfig.model_validate(
            yaml.safe_load((_DEMO_DIR / "config.yaml").read_text(encoding="utf-8"))
        )
        mat = cfg.materials[0]
        assert cfg.physics.damage.solver_approach == "explicit"
        assert cfg.physics.damage.pf_type == "spall"
        assert mat.EOS is not None and mat.EOS.C0 == _C0 and mat.EOS.S1 == _S1
        pf = mat.PF_model.params
        assert pf.model == "zhang_spall_pfczm" and pf.volumetric_tangent == "eos"
        assert pf.drive.eos_energy == "full"
        # eq. 28 without thermal softening
        assert mat.Plastic.T_melt >= 1.0e9

    def test_hugoniot_stress_behind_the_shock(self, demo25_run: dict[str, Any]) -> None:
        """Longitudinal stress rho0 U_s u_p of the EOS Hugoniot behind the shock front."""
        s = -demo25_run["sigma_zz"]
        shocked = s[s > 0.5 * _RHO0 * _U_S * _U_P]
        assert shocked.size > 0
        assert np.median(shocked) == pytest.approx(_RHO0 * _U_S * _U_P, rel=0.03)

    def test_free_surface_arrival_and_plateau(self, demo25_run: dict[str, Any]) -> None:
        t, v = demo25_run["t"], demo25_run["v"]
        t_arr = t[np.argmax(v > _U_P)]
        assert t_arr == pytest.approx(_L / _U_S, rel=0.05), t_arr
        plateau = v[(t > t_arr + 0.03e-6) & (t < t_arr + 0.1e-6)]
        assert plateau.mean() == pytest.approx(_V, rel=0.03), plateau.mean()

    def test_spall_plane_and_pullback(self, demo25_run: dict[str, Any]) -> None:
        v, phi, z = demo25_run["v"], demo25_run["phi"], demo25_run["z"]
        assert phi[-1].max() > 0.5, "the target never spalled"
        assert abs(z[np.argmax(phi[-1])] - (_L - _T_F)) <= 3.0 * _H
        assert phi[-1][z < 0.0].max() < 0.05, "the flyer spalled"
        i_pk = int(np.argmax(v))
        dv = v[i_pk] - v[i_pk:].min()
        sigma_sp = 0.5 * _RHO0 * _C0 * dv
        assert 1.0e9 < sigma_sp < 1.7e9, sigma_sp

    def test_damage_bounded_and_irreversible(self, demo25_run: dict[str, Any]) -> None:
        phi = demo25_run["phi"]
        assert np.isfinite(phi).all()
        assert phi.min() >= -1e-12 and phi.max() <= 1.0 + 1e-12
        assert np.all(np.diff(phi, axis=0) >= -1e-12)
        assert np.isfinite(demo25_run["E_int"]).all() and demo25_run["E_int"].min() >= 0.0

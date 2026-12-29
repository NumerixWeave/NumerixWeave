"""Demo 26 (Zhang et al. 2023 sec. 4.3): expanding SS304L shell, coupled spall + ASB, early time.

The quick 2-D config (quarter ring, h = 25 um, plane strain) runs to 0.4 us, which covers the
first pressure pulse, the free-surface reflection and the spall (paper: no damage before
0.24 us, spall across the wall at ~0.33 us). Checks:

* the follower pressure: during the first pulse and the second stage the nodal forces of the
  inner-surface load sum to p(t) R_i(t) H (1, 1), the quarter arc's resultant in the current
  configuration;
* the spall: at mid-thickness (paper Fig. 9(c)) all around the quarter, after 0.24 us, while
  the ASB damage is still small (ASBs initiate at ~3.7 us);
* the outer-surface velocity: plateau, then the pullback before 0.36 us (paper ~0.33 us);
* the uniform yield scatter U[0.8, 1.2], damage bounds, finite EOS internal energy.
"""

from __future__ import annotations

import gc
import importlib.util
import math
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
_DEMO_DIR = _REPO_ROOT / "examples" / "fem" / "demos" / "26_zhang2023_expanding_shell"
_R_I, _R_O = 1.75e-3, 2.5e-3
_P_MAX = 5.0e9
_P2 = 1.3e9  # second stage of the shipped two-stage wave (inferred, see the README)
_T_LOADS = (0.1e-6, 0.3e-6)  # inside the first pulse and inside the second stage
_T_END = 0.4e-6


def _gen_mesh():
    spec = importlib.util.spec_from_file_location("gen_mesh_26", _DEMO_DIR / "gen_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo26_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    import meshio
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp = tmp_path_factory.mktemp("demo26")
    mesh_path = tmp / "shell_2d_h25um.inp"
    _gen_mesh().write(mesh_path, 25.0e-6, 1)
    raw = yaml.safe_load((_DEMO_DIR / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(mesh_path)
    raw["solver"]["time"]["total"] = _T_END
    raw["output"]["directory"] = str(tmp / "out")
    raw["output"]["time_interval"] = 1.0  # no frame inside the window

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    mesh = meshio.read(mesh_path)
    sets = {k: np.asarray(v, dtype=np.int64) for k, v in mesh.point_sets.items()}
    X = mesh.points
    height = X[:, 2].max() - X[:, 2].min()

    rec: dict[str, Any] = {"t": [], "v_outer": [], "d_t": [], "d_s": [], "loads": []}
    original = manager.strategy._step
    outer = sets["outer"]
    (pressure,) = manager.strategy.components.bc_context.explicit_loads
    f_ext = ti.Vector.field(3, ti.f64, shape=X.shape[0])

    def radial(nodes, v):
        x = X[nodes, :2] + manager.Displacement.to_numpy()[nodes, :2]
        return (x * v[nodes, :2]).sum(axis=1) / np.linalg.norm(x, axis=1)

    def step():
        result = original()
        v = manager.Velocity.to_numpy()
        if len(rec["loads"]) < len(_T_LOADS) and result.time >= _T_LOADS[len(rec["loads"])]:
            pressure.assemble_fext(manager, f_ext, add=False)
            x_in = X[sets["inner"], :2] + manager.Displacement.to_numpy()[sets["inner"], :2]
            # end points of the quarter arc: theta = 0 and theta = 90 deg
            r_ends = np.linalg.norm(x_in[[0, -1]], axis=1)
            rec["loads"].append((pressure.pressure, f_ext.to_numpy().sum(axis=0), r_ends))
        if result.step % 5 == 0:
            rec["t"].append(result.time)
            rec["v_outer"].append(float(radial(outer, v).mean()))
            rec["d_t"].append(manager.Phi.to_numpy().copy())
            rec["d_s"].append(manager.Phi_shear.to_numpy().copy())
        return result

    manager.strategy._step = step
    manager.run()
    yield {
        "X": X,
        "t": np.asarray(rec["t"]),
        "v_outer": np.asarray(rec["v_outer"]),
        "d_t": np.asarray(rec["d_t"]),
        "d_s": np.asarray(rec["d_s"]),
        "loads": rec["loads"],
        "height": height,
        "E_int": manager.E_int_eos.to_numpy(),
        "yield_scale": manager.yield_scale_by_elem.to_numpy(),
    }
    gc.collect()


class TestDemo26ZhangExpandingShell:
    def test_configs_are_the_paper_model(self) -> None:
        from tifem.Sim_managers.config.schema import SimConfig

        cases = (("config.yaml", 15200.0), ("config_2d.yaml", 15200.0), ("config_3d.yaml", 7600.0))
        for name, gsf in cases:
            cfg = SimConfig.model_validate(
                yaml.safe_load((_DEMO_DIR / name).read_text(encoding="utf-8"))
            )
            mat = cfg.materials[0]
            assert cfg.physics.damage.pf_type == "coupled"
            assert cfg.physics.damage.pf_coupling == "coupled"
            assert mat.EOS is not None and mat.yield_scatter_halfwidth == 0.2
            asb, spall = mat.PF_model.params.asb, mat.PF_model.params.spall
            assert asb.Gc == gsf and asb.xi == 0.0 and asb.a1 == 0.8 and asb.a2 == -0.5
            assert asb.drive.plastic and asb.drive.plastic_work == "full" and asb.drive.elastic
            assert spall.drive.eos_energy == "full" and spall.volumetric_tangent == "eos"
            (load,) = cfg.boundary_conditions.loads
            assert load.type == "pressure" and load.region == "inner"
            # The paper has no damage erosion; the 3-D run deletes collapsed elements only.
            ero = cfg.physics.damage.erosion
            if name == "config_3d.yaml":
                assert ero.enabled and ero.phi_threshold is None and ero.min_cfl_ratio == 0.1
                assert ero.mode == "delete" and ero.min_jacobian is None
            else:
                assert not ero.enabled

    def test_the_config_for_several_ranks_is_the_3d_one_cut_along_x(self) -> None:
        from tifem.Sim_managers.config.schema import SimConfig

        ranks, single = (
            yaml.safe_load((_DEMO_DIR / name).read_text(encoding="utf-8"))
            for name in ("config_3d_ranks.yaml", "config_3d.yaml")
        )
        cfg = SimConfig.model_validate(ranks)
        assert (cfg.parallel.decomposition, cfg.parallel.axis) == ("centroid_slab", "x")
        assert ranks["output"].pop("directory") != single["output"].pop("directory")
        assert ranks.pop("name") != single.pop("name")
        del ranks["parallel"], ranks["allow_experimental"]
        assert ranks == single

    def test_follower_pressure_resultant(self, demo26_run: dict[str, Any]) -> None:
        """Nodal pressure forces sum to p(t) H rot(B - A): (r_90, r_0) for the arc A = (r_0, 0) -> B = (0, r_90)."""
        (p1, f1, r1), (p2, f2, r2) = demo26_run["loads"]
        assert p1 == _P_MAX and p2 == _P2
        H = demo26_run["height"]
        for p, f, r in ((p1, f1, r1), (p2, f2, r2)):
            np.testing.assert_allclose(f[:2], p * H * np.array([r[1], r[0]]), rtol=1e-6)
            assert abs(f[2]) <= 1e-9 * p * H * r[0]

    def test_spall_at_mid_thickness_after_the_reflection(self, demo26_run: dict[str, Any]) -> None:
        t, d_t, X = demo26_run["t"], demo26_run["d_t"], demo26_run["X"]
        assert d_t[t < 0.24e-6].max() < 0.05, "spall damage before the paper's 0.24 us"
        final = d_t[-1]
        assert final.max() > 0.9
        depth = (np.hypot(X[:, 0], X[:, 1]) - _R_I) / (_R_O - _R_I)
        theta = np.arctan2(X[:, 1], X[:, 0])
        planes, peaks = [], []
        for a in np.linspace(0.0, 0.5 * np.pi, 10, endpoint=False):
            sel = (theta >= a) & (theta < a + 0.05 * np.pi)  # ten 9-degree sectors
            planes.append(depth[sel][np.argmax(final[sel])])
            peaks.append(final[sel].max())
        assert min(peaks) > 0.5, f"a sector did not spall: {peaks}"
        assert 0.3 < np.mean(planes) < 0.7, planes

    def test_asb_damage_still_small(self, demo26_run: dict[str, Any]) -> None:
        assert demo26_run["d_s"][-1].max() < 0.2

    def test_outer_surface_pullback(self, demo26_run: dict[str, Any]) -> None:
        t, v = demo26_run["t"], demo26_run["v_outer"]
        i_pk = int(np.argmax(np.where(t < 0.26e-6, v, -np.inf)))
        assert 150.0 < v[i_pk] < 300.0, v[i_pk]
        drop = np.flatnonzero((t > t[i_pk]) & (v < 0.8 * v[i_pk]))
        assert drop.size and t[drop[0]] < 0.36e-6, "no pullback before 0.36 us"

    def test_bounds_and_state(self, demo26_run: dict[str, Any]) -> None:
        for key in ("d_t", "d_s"):
            d = demo26_run[key]
            assert np.isfinite(d).all() and d.min() >= -1e-12 and d.max() <= 1.0 + 1e-12
            assert np.all(np.diff(d, axis=0) >= -1e-12)
        E = demo26_run["E_int"]
        assert np.isfinite(E).all() and E.min() >= 0.0 and E.max() > 0.0
        ys = demo26_run["yield_scale"]
        assert ys.min() >= 0.8 and ys.max() <= 1.2
        assert ys.std() == pytest.approx(0.2 / math.sqrt(3.0), rel=0.1)

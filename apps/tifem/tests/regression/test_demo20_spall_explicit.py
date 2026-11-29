"""Demo 20 explicit forward-Euler spall PFF (OFHC Cu): symmetric plate impact in uniaxial strain.

The shipped config drives a V/2 = 100 m/s flyer pulse (t_pulse = 2 t_f / C0 with
t_f = L/2) into a 10 mm plate held in uniaxial strain by lateral rollers. The test
runs it on a 1 x 1 x 40 HEX8 column (h = 250 um = b/2, so the PF length b = 500 um
is resolved along the impact axis) and checks the 1-D plate-impact physics:

* free-surface velocity doubling: v_fs plateaus at 2 u_p = 200 m/s, first reached
  near t = L / C0;
* spall location and time: the reflected tension head meets the pulse tail at
  half the pulse length (~L/2) from the free face, at t ~ 1.5 L / C0; damage
  nucleates there and both plate faces stay pristine;
* spall momentum trap: after the pulse tail has passed the free face
  (t > L/C0 + t_pulse), the spalled scab keeps moving (v_fs stays high), where an
  unspalled plate would come back to rest (v_fs -> 0);
* uniaxial strain: the roller faces keep u_x = u_y = 0; damage in [0, 1], finite
  and irreversible.

The earlier 2 x 2 x 4 CI mesh (h/b = 5) cannot resolve a spall plane, and before
the damage mass carried the Gc/(c_alpha b) scale the forward-Euler sweep advanced
a damage front by one element per step, so with rollers it filled the plate.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO20_CONFIG_PATH = (
    _REPO_ROOT / "examples" / "fem" / "demos" / "20_spall_plate_impact_explicit" / "config.yaml"
)

# Geometry and loading of the shipped config (SI).
_L = 10.0e-3  # plate thickness along z [m]
_U_P = 100.0  # impact-face particle velocity V/2 [m/s]
_C0 = 3940.0  # copper shock speed the pulse is sized with [m/s] (the run itself is elastic-bulk)
_T_PULSE = 2.538e-6  # flyer round trip 2 t_f / C0 with t_f = L/2 [s]

# Test column: h = b/2 along z; the run ends after the pulse tail has passed the free face.
_NZ = 40
_H = _L / _NZ
_T_END = 5.8e-6

_T_ARRIVAL = _L / _C0  # free-surface arrival of the compressive pulse
_T_SPALL = 1.5 * _L / _C0  # reflected tension head meets the pulse tail at ~L/2
_T_TAIL = _L / _C0 + _T_PULSE  # pulse tail reaches the free face


def load_demo20_raw(tmp_path: Path) -> dict[str, Any]:
    """Shipped demo-20 YAML with ``dt: auto`` up to ``_T_END`` and no file output."""
    raw = yaml.safe_load(_DEMO20_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(tmp_path / "column.inp")  # monkeypatched; never read
    raw["solver"]["time"]["dt"] = "auto"
    raw["solver"]["time"]["total"] = _T_END
    raw["output"]["directory"] = str(tmp_path / "out_demo20_spall")
    raw["output"]["mode"] = "step_count"
    raw["output"]["frequency"] = 10**9  # recorded per step below, not written
    raw.pop("debug", None)
    return raw


def column_mesh():
    """1 x 1 x _NZ HEX8 column with the plate node sets, including the roller faces."""
    return hex8_box(
        (1, 1, _NZ),
        (_H, _H, _L),
        {
            "impact_face": "z-",
            "free_face": "z+",
            "x_min": "x-",
            "x_max": "x+",
            "y_min": "y-",
            "y_max": "y+",
        },
    )


def run_demo20_column(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run the shipped config on the column, recording v_fs(t) and phi after every step."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # Free the previous program's cyclic garbage before the reset (see lesson L507).
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    config = SimConfig(**load_demo20_raw(tmp_path))
    mesh = column_mesh()
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))

    manager = UnifiedSimManager(config=config)
    strategy = manager.strategy
    sim = manager  # the manager owns the Taichi fields (the strategy binds it in initialize)
    free = np.asarray(mesh.get_nodes_by_region("free_face"))

    times: list[float] = []
    v_free: list[float] = []
    phis: list[np.ndarray] = []
    original_step = strategy._step

    def recording_step():
        result = original_step()
        times.append(float(result.time))
        v_free.append(float(sim.Velocity.to_numpy()[free, 2].mean()))
        phis.append(sim.Phi.to_numpy().copy())
        return result

    strategy._step = recording_step
    manager.run()

    return {
        "config": config,
        "strategy": strategy,
        "mesh": mesh,
        "z": np.asarray(sim.position.to_numpy())[:, 2],
        "t": np.asarray(times),
        "v_free": np.asarray(v_free),
        "phi": np.asarray(phis),
        "u_final": sim.Displacement.to_numpy(),
    }


@pytest.fixture(scope="module")
def demo20_column_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp_path = tmp_path_factory.mktemp("demo20_spall_column")
    with pytest.MonkeyPatch.context() as monkeypatch:
        return run_demo20_column(tmp_path, monkeypatch)


class TestDemo20SpallExplicit:
    def test_demo20_config_is_explicit_spall_plate_impact(self) -> None:
        """Explicit spall PFF, flyer pulse on the impact face, rollers on all four lateral faces."""
        import warnings

        from tifem.Sim_managers.config.schema import SimConfig

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cfg = SimConfig.model_validate(
                yaml.safe_load(_DEMO20_CONFIG_PATH.read_text(encoding="utf-8"))
            )

        damage = cfg.physics.damage
        assert damage is not None and damage.enabled
        assert damage.solver_approach == "explicit"
        assert damage.pf_type == "spall"
        assert damage.pf_viscosity > 0
        assert cfg.physics.mechanics.analysis_type == "explicit_dynamic"
        assert cfg.solver.damage is None, "solver_approach='explicit' has no inner stagger solve"
        mat = cfg.materials[0]
        assert mat.EOS is None, "elastic bulk; the EOS version is demo fem/25"
        assert mat.PF_model.params.volumetric_tangent == "elastic_bulk"
        assert not cfg.boundary_conditions.initial_velocity, "the specimen starts at rest"

        by_region = {bc.region: bc for bc in cfg.boundary_conditions.dirichlet}
        pulse = by_region["impact_face"]
        assert pulse.field == "velocity" and pulse.value.type == "tabular"
        table = np.asarray(pulse.value.table)
        assert table[:, 1].max() == pytest.approx(_U_P)
        hold = table[table[:, 1] == _U_P, 0]
        assert hold.max() == pytest.approx(_T_PULSE, rel=1e-3)
        for region, comp in (("x_min", "x"), ("x_max", "x"), ("y_min", "y"), ("y_max", "y")):
            bc = by_region[region]
            assert bc.field == "displacement" and bc.components == [comp] and bc.value == 0.0

    def test_demo20_strategy_is_forward_euler(self, demo20_column_run: dict[str, Any]) -> None:
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
            ExplicitForwardEulerPFFStrategy,
        )

        assert isinstance(demo20_column_run["strategy"], ExplicitForwardEulerPFFStrategy)
        assert demo20_column_run["t"][-1] == pytest.approx(_T_END, rel=1e-6)

    def test_demo20_damage_bounded_finite_irreversible(
        self, demo20_column_run: dict[str, Any]
    ) -> None:
        phi = demo20_column_run["phi"]
        assert np.isfinite(phi).all()
        assert phi.min() >= -1e-12 and phi.max() <= 1.0 + 1e-12
        assert np.all(np.diff(phi, axis=0) >= -1e-12), "damage decreased at some node"

    def test_demo20_rollers_hold_uniaxial_strain(self, demo20_column_run: dict[str, Any]) -> None:
        mesh = demo20_column_run["mesh"]
        u = demo20_column_run["u_final"]
        for region, comp in (("x_min", 0), ("x_max", 0), ("y_min", 1), ("y_max", 1)):
            nodes = np.asarray(mesh.get_nodes_by_region(region))
            assert np.abs(u[nodes, comp]).max() == 0.0, region
        assert np.abs(u[:, 2]).max() > 0.0

    def test_demo20_free_surface_velocity_doubles(self, demo20_column_run: dict[str, Any]) -> None:
        """v_fs reaches u_p near t = L/C0 and plateaus at 2 u_p (free-surface doubling)."""
        t, v = demo20_column_run["t"], demo20_column_run["v_free"]
        t_arrival = t[np.argmax(v > _U_P)]
        assert t_arrival == pytest.approx(_T_ARRIVAL, rel=0.15), t_arrival
        plateau = v[(t > _T_ARRIVAL + 0.4e-6) & (t < _T_SPALL + 0.6e-6)]
        assert plateau.size > 0
        assert plateau.mean() == pytest.approx(2.0 * _U_P, rel=0.05), plateau.mean()

    def test_demo20_spall_localises_at_the_predicted_plane(
        self, demo20_column_run: dict[str, Any]
    ) -> None:
        """Damage nucleates near z = L/2 at t ~ 1.5 L/C0; both plate faces stay pristine."""
        t, phi, z = demo20_column_run["t"], demo20_column_run["phi"], demo20_column_run["z"]
        onset = np.argmax(phi.max(axis=1) > 0.5)
        assert phi.max() > 0.5, "the plate never spalled"
        assert t[onset] == pytest.approx(_T_SPALL, rel=0.15), t[onset]
        z_onset = z[np.argmax(phi[onset])]
        assert abs(z_onset - 0.5 * _L) <= 2.0 * _H, z_onset

        final = phi[-1]
        assert abs(z[np.argmax(final)] - 0.5 * _L) <= 1.0e-3
        assert final[z < 0.1 * _L].max() < 0.05, "damage reached the impact face"
        assert final[z > 0.9 * _L].max() < 0.05, "damage reached the free face"

    def test_demo20_spalled_scab_keeps_its_momentum(
        self, demo20_column_run: dict[str, Any]
    ) -> None:
        """After the pulse tail has passed, the free face of an intact plate returns to rest;
        a spalled scab keeps moving.

        Control (same column, damage disabled): v_fs falls 197 -> 12 m/s by 5.5 us and
        ~0 by 5.7 us. With spall it stays at 180-195 m/s.
        """
        t, v = demo20_column_run["t"], demo20_column_run["v_free"]
        late = v[t > _T_TAIL + 0.5e-6]
        assert late.size > 0
        assert late.min() > 0.5 * 2.0 * _U_P, late.min()

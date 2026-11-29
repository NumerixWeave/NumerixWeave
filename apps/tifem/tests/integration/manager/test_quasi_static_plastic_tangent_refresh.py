"""Quasi-static Newton on the small-strain J2 route rebuilds the tangent at every iterate.

The small-strain mechanical operator keeps its first tangent unless the caller forces a
rebuild; the plastic tangent depends on the iterate, so ``QuasiStaticStrategy`` must force it.
A stale (elastic) tangent turns Newton into the initial-stiffness method: 40+ iterations, or no
convergence, on a step that yields nearly every Gauss point. see lesson L491
"""

import numpy as np
from _helpers.tiny_hex8_mesh import hex8_box


def _plastic_config(tmp_path, dirichlet):
    """Raw small-strain quasi-static PowerLawSimp config on a fully integrated HEX8 block, no file output."""
    return {
        "name": "qs_plastic_tangent_refresh",
        "mesh": {"file": str(tmp_path / "mesh.inp"), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": 1000.0, "nu": 0.3, "rho": 1.0},
                "Plastic": {"sigma0": 1.0, "K": 100.0, "n": 1.0},
                "Physical": {"cp": 1.0, "taylor_quinney": 0.0},
            }
        ],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {
            "time": {"total": 1.0, "dt": 1.0, "n_steps": 1},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-9,
                "atol": 1.0e-12,
                "maxiter": 50,
                "nk_eta_choice": "constant",
                "nk_eta_constant": 1.0e-10,
                "nk_krylov_maxiter": 2000,
            },
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 1_000_000, "fields": []},
    }


def _build_manager(monkeypatch, mesh, raw):
    """Construct (not run) a ``UnifiedSimManager`` on ``mesh`` with MeshFactory patched."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))


def test_yielding_step_converges_quadratically(tmp_path, monkeypatch):
    """A 2x2x2 fully integrated block sheared well past yield in one step converges in a few iterations."""
    mesh = hex8_box((2, 2, 2), (2.0, 2.0, 2.0), {"x0": "x-", "x1": "x+"})
    rng = np.random.default_rng(929)
    mesh.XYZnp = mesh.XYZnp + 0.12 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    dirichlet = [
        {"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0},
        {"field": "displacement", "region": "x1", "components": ["z"], "value": 0.01},
    ]
    manager = _build_manager(monkeypatch, mesh, _plastic_config(tmp_path, dirichlet))
    strategy = manager.strategy
    strategy.initialize()
    strategy._step_count = 1
    result = strategy._step()
    assert result.converged, result
    assert (manager.PEEQ.to_numpy() > 0.0).mean() > 0.9  # nearly every Gauss point yielded
    assert result.iterations <= 8, result

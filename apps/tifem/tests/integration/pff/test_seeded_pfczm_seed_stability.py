"""A seeded PF-CZM penny must survive one unloaded history-route phase-field solve.

Demo 14 shrunk to a 5 x 5 x 10 mm bar of 0.5 mm HEX8 cubes (Zhang spall PF-CZM, b = 0.5 mm,
explicit small strain, ``solver_approach: history`` with the FISTA box solve, penny seed of
family ``pfczm`` at mid-length). The bar is at rest and unloaded, so the drive is zero and the
history stays the seeded one; the phase-field solve of the first step minimises the energy

    E = int Gc/(pi b) alpha(d) + (1 - kappa) H omega(d) + Gc b/pi |grad d|^2 dV

over [phi_seed, 1] at that history. Its result must not have more energy than the seed, and
the seed must not grow.

With the demo's parameters (``a1 = 4 K Gf/(pi b ft^2) = 1.20``) the box solve minimises the
quadratic model of E at the seed, whose reaction tangent is negative wherever the seeded
history is positive, and sends a slab across the whole cross-section to phi = 1 while E rises.
With ``ft = 0.6 GPa`` for both the material and the seed (``a1 = 3.34``, above
``m + a2 + 1/2 = 3.17``) the same solve keeps the seed.
"""

import gc
import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230).
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMO14 = _REPO_ROOT / "examples" / "fem" / "demos" / "14_expdyn_jc_pff_seeded_penny"


def _raw(tmp_path: Path, ft: float) -> dict:
    raw = yaml.safe_load((_DEMO14 / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(tmp_path / "bar.inp")  # MeshFactory is patched; never read
    raw["mesh"]["scale_factor"] = 1.0
    raw["boundary_conditions"]["initial_velocity"][0]["value"] = 0.0
    raw["boundary_conditions"].pop("dirichlet", None)
    seed = raw["physics"]["damage"]["initial_damage"][0]
    seed["center"] = [2.5e-3, 2.5e-3, 5.0e-3]
    seed["ft"] = ft
    raw["materials"][0]["PF_model"]["params"]["ft"] = ft
    raw["solver"]["time"]["n_steps"] = 1
    raw["output"]["directory"] = str(tmp_path / "out")
    raw["output"]["fields"] = []
    raw.pop("debug", None)
    return raw


def _pf_energy(sim, params: dict, K: float):
    """Phase-field energy of ``sim``'s mesh (axis-aligned bricks) for a nodal field."""
    from ticonstit.PFF.UniPF_Frac import alpha_host, omega_host

    Gf, ft, b = float(params["Gf"]), float(params["ft"]), float(params["b"])
    kappa = float(params.get("kappa", 1e-8))
    a1 = 4.0 * (K * Gf / ft**2) / (math.pi * b)
    xyz = sim.position.to_numpy().astype(np.float64)
    icon = sim.ICON.to_numpy().astype(np.int64)
    Nq = sim.element.N_qp.to_numpy().astype(np.float64)
    X = xyz[icon]
    centre = X.mean(axis=1)
    half = 0.5 * (X.max(axis=1) - X.min(axis=1))
    xi_v = np.sign(X - centre[:, None, :])
    xi_g = (np.einsum("gv,evd->egd", Nq, X) - centre[:, None, :]) / half[:, None, :]
    f = 1.0 + xi_g[:, :, None, :] * xi_v[:, None, :, :]
    dN = np.empty_like(f)
    for a in range(3):
        o = [c for c in range(3) if c != a]
        dN[..., a] = 0.125 * xi_v[:, None, :, a] * f[..., o[0]] * f[..., o[1]]
    dNdx = dN / half[:, None, None, :]
    wdet = np.prod(half, axis=1)[:, None]

    def energy(phi, hist):
        pe = phi[icon]
        d = pe @ Nq.T
        g = np.einsum("egvd,ev->egd", dNdx, pe)
        dens = (
            Gf / (math.pi * b) * alpha_host(d, 2.0)
            + (1.0 - kappa) * hist * omega_host(d, 2.5, a1, 0.1748, 0.0)
            + (Gf * b / math.pi) * (g * g).sum(-1)
        )
        return float((dens * wdet).sum())

    return energy


@pytest.mark.parametrize(
    "ft",
    [
        pytest.param(
            1.0e9,
            marks=pytest.mark.xfail(
                strict=True,
                reason="demo 14 parameters: the box solve grows the seed to a phi = 1 slab "
                "and raises the phase-field energy",
            ),
            id="demo14_a1_1.20",
        ),
        pytest.param(0.6e9, id="ft_0.6GPa_a1_3.34"),
    ],
)
def test_unloaded_box_solve_keeps_the_seed(tmp_path, monkeypatch, ft):
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, **_TI_CACHE, log_level=ti.WARN)
    mesh = hex8_box((10, 10, 20), (5.0e-3, 5.0e-3, 10.0e-3), {"impact_face": "z-"})
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    raw = _raw(tmp_path, ft)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._sim
    seed = sim.Phi.to_numpy().astype(np.float64)
    hist = sim.History.to_numpy().astype(np.float64)
    assert 0.9 < seed.max() < 1.0  # the penny seed is in place
    elastic = raw["materials"][0]["Elastic"]
    K = float(elastic["E"]) / (3.0 * (1.0 - 2.0 * float(elastic["nu"])))
    energy = _pf_energy(sim, raw["materials"][0]["PF_model"]["params"], K)

    strategy._step()

    phi = sim.Phi.to_numpy().astype(np.float64)
    np.testing.assert_array_equal(sim.History.to_numpy().astype(np.float64), hist)  # no drive
    assert energy(phi, hist) <= energy(seed, hist) * (1.0 + 1e-5)
    assert int((phi > 0.5).sum()) <= int((seed > 0.5).sum()) + 4

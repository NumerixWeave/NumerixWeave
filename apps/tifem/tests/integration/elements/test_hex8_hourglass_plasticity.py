"""Stabilised one-point HEX8 on the small-strain J2 power-law route (warped 2x2x2 block).

The return map sees the mean-gradient strain and keeps its own tangent; the stabilisation is
the elastic K_h, stateless in u. In a yielded state the force/tangent pair is consistent by
finite differences; trial evaluations leave no trace; a load / unload / reload cycle converges
quadratically, unloads elastically, keeps Pi_h equal to 1/2 u^T K_h u at every step and stays
bounded, where the unstabilised one-point block ratchets in hourglass modes.
"""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers.hourglass_hex8 import assemble, build_elastic_manager, elastic_config
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Elements.hex8_hourglass import hex8_hourglass_stiffness, hourglass_stiffness_matrix

_E, _NU, _SIGMA0, _HARD = 1000.0, 0.3, 1.0, 100.0  # yield strain 1e-3, linear hardening
_TIP = 2.0e-2
_STEPS = (1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7)
# t: 0 -> 1 load, 1 -> 2 unload, 2 -> 3 reload (time step 0.5). The implicit small-strain route
# passes the strain increment to the return map with Sim.dt = 1 (quasi-static contract, which
# the strategy enforces before every assembly), so the direct force / tangent probes set it too.
_TABLE = [[0.0, 0.0], [1.0, _TIP], [2.0, 0.0], [3.0, _TIP]]


def _plastic_manager(tmp_path, hourglass_control):
    """Warped 2x2x2 one-point block, PowerLawSimp, tabular tip deflection; returns (mesh, manager, rng)."""
    mesh = hex8_box((2, 2, 2), (2.0, 2.0, 2.0), {"x0": "x-", "x1": "x+"})
    rng = np.random.default_rng(929)
    mesh.XYZnp = mesh.XYZnp + 0.12 * rng.uniform(-1.0, 1.0, mesh.XYZnp.shape)
    dirichlet = [
        {"field": "displacement", "region": "x0", "components": ["x", "y", "z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "x1",
            "components": ["z"],
            "value": {"type": "tabular", "table": _TABLE},
        },
    ]
    raw = elastic_config(tmp_path, hourglass_control, dirichlet)
    raw["materials"] = [
        {
            "id": 0,
            "regions": [0],
            "type": "PowerLawSimp",
            "Elastic": {"E": _E, "nu": _NU, "rho": 1.0},
            "Plastic": {"sigma0": _SIGMA0, "K": _HARD, "n": 1.0},
            "Physical": {"cp": 1.0, "taylor_quinney": 0.0},
        }
    ]
    raw["solver"]["time"] = {"total": 3.0, "dt": 0.5, "n_steps": 6}
    # the return map converges to its own tolerance, so the global residual floor is ~1e-10
    raw["solver"]["mechanical"].update(rtol=1.0e-9, atol=1.0e-12)
    with pytest.MonkeyPatch.context() as mp:
        manager = build_elastic_manager(mp, mesh, raw)
    manager.dt = 1.0  # rate-independent quasi-static contract (QuasiStaticStrategy)
    return mesh, manager, rng


def _run_cycle(manager):
    """Six 0.5 steps of the load / unload / reload table; yields after every converged step."""
    strategy = manager.strategy
    strategy.initialize()
    for k in range(6):
        strategy._step_count = k + 1
        result = strategy._step()
        strategy._time = result.time
        assert result.converged, (k, result)
        yield k, result


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    mesh, manager, rng = _plastic_manager(
        tmp_path_factory.mktemp("hg_plastic"), "deviatoric_fluctuation"
    )
    integ = manager.strategy.components.fe_operators["mechanical"].integrator
    X = manager.position.to_numpy()
    conn = manager.ICON.to_numpy().astype(np.int64)
    factors = hex8_hourglass_stiffness(X[conn], _E / (2.0 * (1.0 + _NU)))
    shear = np.zeros_like(X)
    shear[:, 0] = 1.0e-2 * X[:, 2]  # gamma_xz = 1e-2 = 10 x yield
    u_yield = shear + 2.0e-3 * rng.standard_normal(X.shape)
    return SimpleNamespace(
        m=manager,
        integ=integ,
        mesh=mesh,
        X=X,
        conn=conn,
        n=X.shape[0],
        Kh=hourglass_stiffness_matrix(factors.basis, factors.stabilisation),
        u_yield=u_yield.reshape(-1),
    )


def _force(b, u):
    b.m.Displacement.from_numpy(np.asarray(u).reshape(-1, 3))
    b.m.Force.fill(0.0)
    b.integ.Calc_Inner_Force()
    return b.m.Force.to_numpy().reshape(-1)


def _tangent(b, u):
    b.m.Displacement.from_numpy(np.asarray(u).reshape(-1, 3))
    b.integ.Calc_Element_Stiffness()
    return assemble(b.m.Ktangent.to_numpy(), b.conn, b.n).toarray()


def _host_stabilisation_energy(b, u):
    U = np.asarray(u).reshape(-1, 3)[b.conn].reshape(len(b.conn), 24)
    return 0.5 * np.einsum("ei,eij,ej->e", U, b.Kh, U)


def test_yielded_tangent_is_the_derivative_of_the_force(block):
    """In a yielded state (shear 10x yield + non-affine noise), FD of the force converge to the tangent."""
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    assert isinstance(block.integ, MechanicalIntegrator)
    assert block.integ.has_plastic_archive and block.integ._hourglass_control
    u = block.u_yield
    _force(block, u)
    assert block.m.PEEQ.to_numpy().min() > 0.0  # every element yielded
    K = _tangent(block, u)
    v = np.random.default_rng(5).standard_normal(u.size)
    v /= np.linalg.norm(v)
    Kv = K @ v
    errors = [
        np.linalg.norm((_force(block, u + h * v) - _force(block, u - h * v)) / (2 * h) - Kv)
        / np.linalg.norm(Kv)
        for h in _STEPS
    ]
    assert errors[0] / errors[1] > 50.0, errors  # second order
    assert min(errors) < 1e-9, errors


def test_stabilisation_is_stateless_under_trial_evaluations(block):
    """A rejected trial leaves the force unchanged; Pi_h is 1/2 u^T K_h u in any plastic state."""
    u1 = block.u_yield
    f1 = _force(block, u1)
    _force(block, 3.0 * u1)  # trial at a different (more plastic) state, never committed
    f2 = _force(block, u1)
    assert np.abs(f2 - f1).max() <= 1e-13 * np.abs(f1).max()
    stab = block.integ.hourglass_energies()
    assert np.isnan(stab[:, 0]).all()  # no stored base potential on the plastic route
    host = _host_stabilisation_energy(block, u1)
    assert np.abs(stab[:, 1] - host).max() <= 1e-12 * host.max()


def test_load_unload_reload_cycle(block):
    """Load to 2e-2, unload, reload: every step converges quadratically, the first unloading half-step is
    elastic, PEEQ never decreases, Pi_h stays 1/2 u^T K_h u and no node runs past the tip."""
    for name in ("Displacement", "Displacement0", "Stress", "Stress0", "Strain", "Strain0"):
        getattr(block.m, name).fill(0.0)
    for name in ("PEEQ", "PEEQ0"):
        getattr(block.m, name).fill(0.0)
    peeq, stab_err = [], []
    for k, result in _run_cycle(block.m):
        assert result.iterations <= 8, (k, result)  # consistent tangent: quadratic Newton
        peeq.append(block.m.PEEQ.to_numpy().max())
        u = block.m.Displacement.to_numpy().reshape(-1)
        stab = block.integ.hourglass_energies()[:, 1]
        host = _host_stabilisation_energy(block, u)
        stab_err.append(np.abs(stab - host).max() / max(host.max(), 1e-300))
    # t = 0.5, 1.0 load; 1.5 half unload (elastic); 2.0 unloaded (reverse yield); 2.5, 3.0 reload
    assert peeq[1] > peeq[0] > 0.0
    assert peeq[2] == pytest.approx(peeq[1], rel=1e-12, abs=0.0)
    assert all(b >= a - 1e-15 for a, b in pairwise(peeq))
    assert max(stab_err) < 1e-12, stab_err
    assert np.abs(block.m.Displacement.to_numpy()).max() <= 1.05 * _TIP


def test_unstabilised_one_point_block_ratchets(tmp_path):
    """The same cycle without control converges but drifts in hourglass modes past the tip deflection.

    The drift is seeded by roundoff, so its size is arch-dependent: macOS arm64 and Linux x64 run
    past 2x the tip, CUDA reached 1.56x (A100 run). The stabilised cycle stays within
    1.05x (test_load_unload_reload_cycle), so 1.25x separates the two on every arch.
    """
    _mesh, manager, _rng = _plastic_manager(tmp_path, "none")
    for _k, _result in _run_cycle(manager):
        pass
    assert np.abs(manager.Displacement.to_numpy()).max() > 1.25 * _TIP


@pytest.mark.parametrize(
    ("state", "fragment"),
    [
        ({"_formulation": "small_strain"}, None),
        ({"_formulation": "total_lagrangian"}, "_tl_store_cmat_kernel / _tl_contract_kernel"),
        ({"_formulation": "small_strain", "_grouped": True}, "grouped"),
        ({"_formulation": "small_strain", "_compose_eos": True}, "EOS-composed"),
        ({"_formulation": "small_strain", "_finite_strain_state_hist": True}, "finite-strain"),
    ],
)
def test_plastic_integrator_route_gate(state, fragment):
    """The plastic integrator itself accepts only its ungrouped small-strain return-map route."""
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    flags = {"_grouped": False, "_finite_strain_state_hist": False, "_compose_eos": False}
    message = MechanicalIntegrator._hourglass_route_error(SimpleNamespace(**{**flags, **state}))
    if fragment is None:
        assert message == ""
    else:
        assert fragment in message

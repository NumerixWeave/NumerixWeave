"""``Elastic.model: field`` through the full quasi-static solve on a hex8 bar (TL and small strain).

A uniform field reproduces the anisotropic/isotropic law, a two-region series bar matches the
analytic split after refilling the field, and hp_multigrid caches on the tangent revision.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

NX, NY, NZ = 6, 2, 2
LX, LY, LZ = 6.0e-3, 2.0e-3, 2.0e-3  # m
SIGMA = 1.0e3  # Pa: tiny load, strains ~1e-8, so TL non-linearity is ~1e-8


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, **_TI_CACHE)
    yield


def _ortho_C(scale=1.0):
    C = np.diag([200.0, 180.0, 160.0, 60.0, 55.0, 50.0])
    C[0, 1] = C[1, 0] = 40.0
    C[0, 2] = C[2, 0] = 35.0
    C[1, 2] = C[2, 1] = 38.0
    C[0, 3] = C[3, 0] = 4.0
    return C * 1e9 * scale


def _iso_nu0_C(E):
    # nu = 0: lambda = 0, mu = E/2; Pattern-1 shear diagonal = mu
    return np.diag([E, E, E, E / 2, E / 2, E / 2])


def _write_bar(path):
    import meshio

    xs, ys, zs = (np.linspace(0, L, n + 1) for L, n in ((LX, NX), (LY, NY), (LZ, NZ)))
    nid = lambda i, j, k: (k * (NY + 1) + j) * (NX + 1) + i  # noqa: E731
    pts = np.array([[x, y, z] for z in zs for y in ys for x in xs])
    cells = []
    for k in range(NZ):
        for j in range(NY):
            for i in range(NX):
                cells.append([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                              nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)])  # fmt: skip
    tol = 1e-12
    sets = {
        "x0": np.flatnonzero(np.abs(pts[:, 0]) < tol),
        "y0": np.flatnonzero(np.abs(pts[:, 1]) < tol),
        "z0": np.flatnonzero(np.abs(pts[:, 2]) < tol),
    }
    end = np.abs(pts[:, 0] - LX) < tol
    on_y = (np.abs(pts[:, 1]) < tol) | (np.abs(pts[:, 1] - LY) < tol)
    on_z = (np.abs(pts[:, 2]) < tol) | (np.abs(pts[:, 2] - LZ) < tol)
    n_adj = 4 // (1 + on_y) // (1 + on_z)  # elements sharing an end-face node: 4 / 2 / 1
    a_el = (LY / NY) * (LZ / NZ)
    loads = {}
    for n in (1, 2, 4):
        sel = np.flatnonzero(end & (n_adj == n))
        sets[f"load{n}"] = sel
        loads[f"load{n}"] = SIGMA * a_el * n / 4.0
    m = meshio.Mesh(pts, [("hexahedron", np.array(cells, dtype=np.int32))],
                    point_sets={k: v.astype(np.int32) for k, v in sets.items()},
                    cell_sets={"0": [np.arange(len(cells), dtype=np.int32)]})  # fmt: skip
    m.write(path)
    return loads


def _config(
    mesh_path,
    loads,
    elastic,
    out_dir,
    formulation="total_lagrangian",
    precond="diagonal",
    hp_opts=None,
    rtol=1.0e-8,
):
    dirichlet = [
        {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "y0", "components": ["y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
    ]
    return {
        "name": "elastic_field_bar",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "dim": 3, "integration": "full"},
        "physics": {"mechanics": {"enabled": True, "formulation": formulation, "analysis_type": "quasi_static"}},
        "materials": [{"id": 0, "regions": [0], "type": "Elastic", "Elastic": elastic}],
        "boundary_conditions": {
            "dirichlet": dirichlet,
            "loads": [{"type": "traction", "region": k, "value": [f, 0.0, 0.0]} for k, f in loads.items()],
        },
        "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
                   "mechanical": {"type": "newton_krylov", "linear_solver": "cg", "preconditioner": precond,
                                  **({"hp_multigrid": dict(hp_opts or {})} if precond == "hp_multigrid" else {}),
                                  "rtol": rtol, "atol": 1.0e-30, "maxiter": 10, "line_search": "none",
                                  "nk_eta_choice": "constant", "nk_eta_constant": 1.0e-13,
                                  "nk_krylov_maxiter": 20000}},
        "output": {"directory": str(out_dir), "frequency": 1, "format": "npz", "fields": ["displacement"]},
        "optimization": {"ti_type": "f64"},
    }  # fmt: skip


def _manager(tmp_path, elastic, **kw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp_path / "bar.inp"
    loads = _write_bar(mesh)
    cfg = SimConfig(**_config(mesh, loads, elastic, tmp_path / "out", **kw))
    return UnifiedSimManager(config=cfg)


def _resolve(manager, **kw):
    res = manager.solve_static(**kw)
    assert res.converged, res
    return manager.Displacement.to_numpy()


def _centroids(manager):
    X = manager.position.to_numpy()
    return X[manager.ICON.to_numpy()].mean(axis=1)


def test_uniform_field_reproduces_anisotropic(tmp_path):
    C = _ortho_C()
    m_a = _manager(tmp_path, {"model": "anisotropic", "C_voigt": C.tolist(), "rho": 1.0})
    m_a.run()
    U_a = m_a.Displacement.to_numpy()
    S_a = m_a.Stress.to_numpy()

    m_f = _manager(tmp_path, {"model": "field", "C_voigt": C.tolist(), "rho": 1.0})
    integ = m_f.components.fe_operators["mechanical"].integrator
    assert integ._oriented_eval_pk2 and integ._gp_indexed_eval_pk2
    m_f.run()
    U_f = m_f.Displacement.to_numpy()
    S_f = m_f.Stress.to_numpy()
    assert np.abs(U_a).max() > 0
    # Two separate Newton-Krylov solves, each converged only to the solver rtol of 1e-8. On
    # arm64 CPU both runs take the same arithmetic path and agree to 1e-10. Elsewhere the
    # Krylov reductions round differently between the two operators (CUDA reductions are
    # also order-nondeterministic; measured miss 2.7e-9 relative), so the comparison cannot
    # be tighter than the solver tolerance: 1e-7, one decade of margin over it.
    rtol = 1e-10 if ti.lang.impl.current_cfg().arch == ti.arm64 else 1e-7
    np.testing.assert_allclose(U_f, U_a, rtol=rtol, atol=rtol * np.abs(U_a).max())
    np.testing.assert_allclose(S_f, S_a, rtol=rtol, atol=rtol * np.abs(S_a).max())


def test_two_region_series_bar_and_refill(tmp_path):
    from tifem.Sim_managers.elastic_field import elastic_field_law

    E1, E2 = 100e9, 40e9
    # Newton tolerance above the round-off floor of the residual. The strains are about 1e-8,
    # so F = I + H keeps only about 8 digits of H, and the TL stress is resolved to about
    # eps |C| = 2.2e-16 * 1e11 = 2e-5 Pa. Times about 1e-6 m^2 of face area per node, that is
    # about 2e-11 N per nodal force: the measured floor is 2.2e-11. The initial residual is
    # 1.5e-3, so rtol 1e-8 gives tol = 1.5e-11, below the floor. One rounding then decides
    # between 'converged' and 'stagnated' (reference: converged; engine paths: stagnated at
    # 2.2e-11 after 3 iterations). rtol 1e-6 gives tol = 1.5e-9, about 70 times the floor.
    # Since eta = 1e-13, the first Newton step already solves the nearly linear problem to
    # the TL non-linearity (about 1e-8 relative), far inside the 1e-6 checks below. The
    # repeated solves start from zero along the same path, so their 1e-10 comparisons hold.
    m = _manager(
        tmp_path, {"model": "field", "C_voigt": _iso_nu0_C(E1).tolist(), "rho": 1.0}, rtol=1.0e-6
    )
    law = elastic_field_law(m)
    ngp = m.element.nGP
    assert (law.n_elem, law.n_gp) == (m.NELM, ngp) == (NX * NY * NZ, 8)
    m.run()
    U0 = m.Displacement.to_numpy()
    X = m.position.to_numpy()
    end = np.abs(X[:, 0] - LX) < 1e-12
    np.testing.assert_allclose(U0[end, 0], SIGMA * LX / E1, rtol=1e-6)

    # soft second half: series springs, exact for nu = 0 under symmetry rollers
    xc = _centroids(m)[:, 0]
    C = np.broadcast_to(_iso_nu0_C(E1), (m.NELM, 6, 6)).copy()
    C[xc > LX / 2] = _iso_nu0_C(E2)
    law.set_C_voigt(C)
    U1 = _resolve(m)
    expect = SIGMA * (LX / 2 / E1 + LX / 2 / E2)
    np.testing.assert_allclose(U1[end, 0], expect, rtol=1e-6)
    np.testing.assert_allclose(m.Stress.to_numpy()[..., 0], SIGMA, rtol=1e-6)
    mid = np.abs(X[:, 0] - LX / 2) < 1e-12
    np.testing.assert_allclose(U1[mid, 0], SIGMA * LX / 2 / E1, rtol=1e-6)

    # Mandel (23-13-12) input of the same field gives the same solution
    s2 = np.sqrt(2.0)
    w = np.array([1, 1, 1, s2, s2, s2])
    perm = [0, 1, 2, 5, 4, 3]  # Mandel slots (11 22 33 23 13 12) <- Pattern-1 slots
    M = (C * np.outer(w, w))[:, perm][:, :, perm]
    law.set_C_mandel(M, "23-13-12")
    U1m = _resolve(m)
    np.testing.assert_allclose(U1m, U1, rtol=1e-10, atol=1e-10 * np.abs(U1).max())

    # back to the uniform field: reproduces the first solve, no state left behind
    law.set_C_voigt(_iso_nu0_C(E1))
    U2 = _resolve(m)
    np.testing.assert_allclose(U2, U0, rtol=1e-10, atol=1e-10 * np.abs(U0).max())
    assert law.n_fills == 4


def test_elastic_field_law_refuses_non_field(tmp_path):
    from tifem.Sim_managers.elastic_field import elastic_field_law

    m = _manager(tmp_path, {"model": "anisotropic", "C_voigt": _ortho_C().tolist(), "rho": 1.0})
    integ = m.components.fe_operators["mechanical"].integrator
    assert integ._oriented_eval_pk2 and not integ._gp_indexed_eval_pk2
    with pytest.raises(TypeError, match=r"not an Elastic\.model='field'"):
        elastic_field_law(m)


def _iso_C(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] = lam + 2 * mu
    C[range(3, 6), range(3, 6)] = mu  # Pattern-1 shear diagonal
    return C


def test_small_strain_uniform_field_reproduces_isotropic(tmp_path):
    E, nu = 100e9, 0.3
    m_i = _manager(
        tmp_path, {"model": "isotropic", "E": E, "nu": nu, "rho": 1.0}, formulation="small_strain"
    )
    m_i.run()
    U_i = m_i.Displacement.to_numpy()
    S_i = m_i.Stress.to_numpy()

    m_f = _manager(tmp_path, {"model": "field", "C_voigt": _iso_C(E, nu).tolist(), "rho": 1.0},
                   formulation="small_strain")  # fmt: skip
    integ = m_f.components.fe_operators["mechanical"].integrator
    assert integ._gp_indexed_small_strain
    assert not integ._oriented_eval_pk2 and not integ._gp_indexed_eval_pk2
    res = m_f.solve_static()  # before any run(): initialises the strategy itself
    assert res.converged and res.iterations == 1, res
    assert res.metadata["linear_iterations"] > 0
    U_f = m_f.Displacement.to_numpy()
    assert np.abs(U_i).max() > 0
    np.testing.assert_allclose(U_f, U_i, rtol=1e-12, atol=1e-12 * np.abs(U_i).max())
    np.testing.assert_allclose(
        m_f.Stress.to_numpy(), S_i, rtol=1e-12, atol=1e-12 * np.abs(S_i).max()
    )


@pytest.mark.parametrize("precond", ["diagonal", "block_jacobi", "hp_multigrid"])
def test_small_strain_refill_resolve_series_bar(tmp_path, precond):
    from tifem.Sim_managers.elastic_field import elastic_field_law

    E1, E2 = 100e9, 40e9
    m = _manager(tmp_path, {"model": "field", "C_voigt": _iso_nu0_C(E1).tolist(), "rho": 1.0},
                 formulation="small_strain", precond=precond)  # fmt: skip
    law = elastic_field_law(m)
    X = m.position.to_numpy()
    end = np.abs(X[:, 0] - LX) < 1e-12
    mid = np.abs(X[:, 0] - LX / 2) < 1e-12

    res0 = m.solve_static()
    assert res0.converged and res0.iterations == 1, res0
    U0 = m.Displacement.to_numpy()
    np.testing.assert_allclose(U0[end, 0], SIGMA * LX / E1, rtol=1e-9)
    K0 = m.Ktangent.to_numpy()

    # soft second half. A stale (E1) tangent would leave a residual of order
    # (1 - E2/E1) after the first Newton step, so ONE iteration proves that the
    # tangent and the preconditioner were rebuilt for the refilled field.
    xc = _centroids(m)[:, 0]
    C = np.broadcast_to(_iso_nu0_C(E1), (m.NELM, 6, 6)).copy()
    C[xc > LX / 2] = _iso_nu0_C(E2)
    law.set_C_voigt(C)
    res1 = m.solve_static()
    assert res1.converged and res1.iterations == 1, res1
    assert not np.allclose(m.Ktangent.to_numpy(), K0)
    U1 = m.Displacement.to_numpy()
    np.testing.assert_allclose(U1[end, 0], SIGMA * (LX / 2 / E1 + LX / 2 / E2), rtol=1e-9)
    np.testing.assert_allclose(U1[mid, 0], SIGMA * LX / 2 / E1, rtol=1e-9)
    np.testing.assert_allclose(m.Stress.to_numpy()[..., 0], SIGMA, rtol=1e-9)

    # back to the first field, warm-started from the soft-half solution
    law.set_C_voigt(_iso_nu0_C(E1))
    U2 = _resolve(m, warm_start=True)
    np.testing.assert_allclose(U2, U0, rtol=1e-9, atol=1e-9 * np.abs(U0).max())
    np.testing.assert_allclose(m.Ktangent.to_numpy(), K0, rtol=1e-14, atol=0)


def test_small_strain_hp_multigrid_revision_cache_and_frozen_reference(tmp_path):
    from tifem.Sim_managers.elastic_field import elastic_field_law

    E1, E2 = 100e9, 40e9
    for refresh in ("on_change", "frozen"):
        sub = tmp_path / refresh
        sub.mkdir()
        m = _manager(sub, {"model": "field", "C_voigt": _iso_nu0_C(E1).tolist(), "rho": 1.0},
                     formulation="small_strain", precond="hp_multigrid", hp_opts={"refresh": refresh})  # fmt: skip
        law = elastic_field_law(m)
        pre = m.components.solvers.preconditioner
        op = m.components.fe_operators["mechanical"]
        X = m.position.to_numpy()
        end = np.abs(X[:, 0] - LX) < 1e-12
        assert pre.frozen is (refresh == "frozen")

        U0 = _resolve(m)
        rev0, A_ref = op.tangent_revision, pre.levels[0].A_csr.toarray()
        assert rev0 >= 1 and pre.n_builds == 1
        _resolve(m)  # same stiffness: no re-assembly, no re-pull
        assert (
            op.tangent_revision == rev0
            and pre.n_builds == 1
            and pre.n_refreshes == 0
            and pre.n_skipped >= 1
        )

        xc = _centroids(m)[:, 0]
        C = np.broadcast_to(_iso_nu0_C(E1), (m.NELM, 6, 6)).copy()
        C[xc > LX / 2] = _iso_nu0_C(E2)
        law.set_C_voigt(C)
        res = m.solve_static()
        assert res.converged and res.iterations == 1, res
        assert op.tangent_revision == rev0 + 1
        np.testing.assert_allclose(
            m.Displacement.to_numpy()[end, 0], SIGMA * (LX / 2 / E1 + LX / 2 / E2), rtol=1e-9
        )
        # (a refresh is numeric, or a full rebuild when the CSR's stored-zero pattern moved)
        if refresh == "frozen":  # the reference (E1) hierarchy is kept; the answer is still exact
            assert pre.n_builds + pre.n_refreshes == 1
            np.testing.assert_array_equal(pre.levels[0].A_csr.toarray(), A_ref)
            pre.invalidate()
            _resolve(m)
        assert pre.n_builds + pre.n_refreshes == 2
        assert not np.allclose(pre.levels[0].A_csr.toarray(), A_ref)
        law.set_C_voigt(_iso_nu0_C(E1))
        np.testing.assert_allclose(_resolve(m), U0, rtol=1e-9, atol=1e-9 * np.abs(U0).max())
        # Free this program's objects before the reset: collected after the next ti.init they
        # corrupt the new program (segfault / garbage solve)
        del m, law, pre, op
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN, **_TI_CACHE)

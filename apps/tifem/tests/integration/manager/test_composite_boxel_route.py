"""Composite boxels with a Chen (2021) interface through the manager: patch tests and Newton.

Specimen: a 6 x 1 x 1 column of 1 mm HEX8 elements along x, phase 0 (E0 = 100 GPa) up to
x = 2.75 mm and phase 1 (E1 = 40 GPa) beyond, so element 2 is a pair element cut at
``c = 0.75`` by a plane normal to x (``a_gamma = 1/h``).

Closed form of the serial laminate with a cohesive plane. Under uniaxial strain (rollers on all
lateral faces) every phase carries the same axial stress ``sigma`` with ``eps_p = sigma / M_p``,
``M = E (1 - nu) / ((1 + nu) (1 - 2 nu))``; the jump adds ``a_gamma h s_n = s_n`` to the end
displacement, so

    U = sigma Phi + s_n,   Phi = h (2/M0 + c/M0 + (1 - c)/M1 + 3/M1).

The frictionless Chen law at the committed damage ``z_n``: ``sigma = (1 - z) K s`` for
``s >= 0`` with ``z = max(z_n, zhat)``, ``zhat = (q - 1) / (eta q)``, ``q = s / s0``. Under
growing damage this is the linear envelope ``sigma = t0 (sc - s) / (sc - s0)``, so a step either
stays on the secant ``sigma = U / (Phi + 1 / ((1 - z_n) K))`` (when that gives ``zhat <= z_n``)
or lands on the envelope, ``s = (U - Phi t0 sc / (sc - s0)) / (1 - Phi t0 / (sc - s0))``.
Mode II (``u_y`` prescribed, ``u_x = u_z = 0``) is the same with ``G = E / 2`` (``nu = 0``),
the tangential law and ``U = tau Phi_s + s_t``.

``K -> infinity`` recovers the perfect-bond laminate of demo 27.
"""

import csv
import glob
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import (
    WEAK,
    H,
    column_labels,
    composite_deck,
    simple_shear_bcs,
    uniaxial_strain_bcs,
    write_specimen,
)

pytest.importorskip("torch")

from tifem.Sim_managers.config.schema import SimConfig

C = 0.75
E0, E1 = 100.0e9, 40.0e9


def _manager(cfg):
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**cfg))


def _law(t0, G, eta):
    K = t0**2 / (2.0 * (1.0 - eta) * G)
    return K, t0 / K, 2.0 * G / t0


def _laminate_step(U, z_n, Phi, t0, G, eta):
    """(traction, separation, z) of the closed form at end displacement ``U >= 0``."""
    K, s0, sc = _law(t0, G, eta)
    sig = U / (Phi + 1.0 / ((1.0 - z_n) * K))
    s = sig / ((1.0 - z_n) * K)
    q = s / s0
    zhat = 0.0 if q <= 1.0 else min(1.0, (q - 1.0) / (eta * q))
    if zhat <= z_n:
        return sig, s, z_n
    s = (U - Phi * t0 * sc / (sc - s0)) / (1.0 - Phi * t0 / (sc - s0))
    q = s / s0
    z = min(1.0, (q - 1.0) / (eta * q))
    return t0 * (sc - s) / (sc - s0), s, z


def _steps(out_dir):
    for step in sorted(glob.glob(str(Path(out_dir) / "step_*"))):
        yield {p.stem: np.load(p) for p in Path(step).glob("*.npy")}


def test_never_opening_interface_reproduces_the_perfect_bond_laminate(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    nu, U = 0.25, 6.0e-7
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    # K = t0^2 / (2 (1 - eta) G) = 1e24 Pa/m, s0 = 1e-11 m: the plane never reaches its strength.
    stiff = {"t0n": 1.0e13, "t0t": 1.0e13, "GIc": 5.0e3, "GIIc": 5.0e3, "eta_shape": 0.99}
    cfg = composite_deck(tmp_path, nu=nu, interface=stiff, dirichlet=uniaxial_strain_bcs(U))
    manager = _manager(cfg)
    manager.run()
    M = {p: E * (1 - nu) / ((1 + nu) * (1 - 2 * nu)) for p, E in ((0, E0), (1, E1))}
    Phi = H * (2 / M[0] + C / M[0] + (1 - C) / M[1] + 3 / M[1])
    K = _law(1.0e13, 5.0e3, 0.99)[0]
    sigma_xx = manager.Stress.to_numpy()[..., 0]
    exact = U / (Phi + 1.0 / K)
    perfect = U / Phi
    # Measured 1.1e-15 against the closed form with the interface compliance and 1.1e-11
    # against the perfect bond, which differs from it by 1 / (K Phi) = 1.1e-11 relative.
    np.testing.assert_allclose(sigma_xx, exact, rtol=1e-10)
    np.testing.assert_allclose(sigma_xx, perfect, rtol=1e-10)
    out = manager.strategy._mech_op.interface_output_fields()
    assert out["interface_z"].max() == 0.0
    # The opening (1e-11 m) is set by the local traction tolerance 1e-10 t0 = 1e3 Pa against a
    # 6.6 MPa traction, so it is checked to that solve's tolerance, not to 1e-10.
    np.testing.assert_allclose(out["interface_s"][2, :, 0], exact / K, rtol=1e-6)


# Nonlinear-solver settings of the mode-I path: the helper deck's (no line search, constant
# forcing term), the schema defaults (Armijo line search, Eisenstat-Walker forcing term), and a
# tangent assembled once per step (modified Newton).
_SOLVER_VARIANTS = {
    "exact_newton": {},
    "schema_defaults": {"line_search": None, "nk_eta_choice": None, "nk_eta_constant": None},
    "tangent_per_step": {"tangent_update_freq": "per_step"},
}


@pytest.mark.parametrize("variant", list(_SOLVER_VARIANTS))
def test_mode_one_path_follows_the_laminate_closed_form(
    tmp_path, fresh_taichi_cpu_runtime_per_test, variant
):
    """Load into softening, unload, reload past the previous maximum; damage never heals."""
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    table = [[0.0, 0.0], [0.4, 5.0e-6], [0.6, 2.0e-6], [1.0, 6.0e-6]]
    cfg = composite_deck(
        tmp_path,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=20,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    mechanical = cfg["solver"]["mechanical"]
    for key, value in _SOLVER_VARIANTS[variant].items():
        if value is None:
            mechanical.pop(key, None)
        else:
            mechanical[key] = value
    manager = _manager(cfg)
    manager.run()
    Phi = H * (2 / E0 + C / E0 + (1 - C) / E1 + 3 / E1)
    t0, G, eta = WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"]
    z_n, z_prev, worst, softened, unloaded = 0.0, 0.0, 0.0, 0, 0
    for fields in _steps(tmp_path / "out"):
        U = float(fields["displacement"][:, 0].max())
        sig, s, z = _laminate_step(U, z_n, Phi, t0, G, eta)
        stress = fields["stress"][..., 0]
        worst = max(worst, np.abs(stress - sig).max() / t0)
        z_gp = fields["interface_z"][2]
        np.testing.assert_allclose(z_gp, z, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(fields["interface_s"][2, :, 0], s, rtol=1e-10)
        assert z_gp.min() >= z_prev  # irreversibility
        softened += int(z > z_n)
        unloaded += int(z == z_n and z_n > 0.0)
        z_n, z_prev = z, z_gp.min()
    assert softened >= 3 and unloaded >= 3, (softened, unloaded)
    assert z_n > 0.99
    # Measured 1.1e-14 of t0 over the 20 steps for every variant (z reaches 0.9975). The bound
    # is ten times the local-solve traction tolerance (1e-10 t0).
    assert worst < 1.0e-9, worst

    # Near full damage the cut element's tangent has negative x-diagonal entries (normal
    # softening outweighs the decayed shear stiffness). Its point-Jacobi contribution is |K_ii|,
    # so the diagonal preconditioner never sees the negative value (floored at 1e-10, it would
    # scale those rows by 1e10).
    sim = manager.strategy._sim
    sim.GlobalDiag.fill(0.0)
    manager.strategy._mech_op.composite.Calc_Element_Stiffness()
    k_diag = np.diag(sim.Ktangent.to_numpy()[2])
    assert k_diag[0::3].max() < 0.0, k_diag
    nodes = sim.ICON.to_numpy()[2]
    np.testing.assert_array_equal(sim.GlobalDiag.to_numpy()[nodes], np.abs(k_diag).reshape(8, 3))


def test_dissipation_at_full_separation_equals_the_fracture_energy(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Mode I to complete separation (z = 1): the work done equals ``A_cut Gc``.

    At full separation the stress is zero, so no elastic energy is left and the external work
    per unit cross-section, ``int sigma dU``, is the dissipated energy, ``a_gamma V / A Gc = Gc``
    for the cut ``h x h`` plane. The response is piecewise linear in ``U`` with kinks at the peak
    ``U_p = t0 Phi + s0`` and at ``U = sc``; both are step ends, so the trapezoidal sum is exact
    up to the solves. Each step stress is within the local traction tolerance ``1e-10 t0``,
    which bounds the work error by ``1e-10 t0 U_end = 2.4e-10 Gc``; the bound used is 1e-9.
    """
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    t0, G, eta = WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"]
    _K, s0, sc = _law(t0, G, eta)
    Phi = H * (2 / E0 + C / E0 + (1 - C) / E1 + 3 / E1)
    U_end = 8.0e-6
    table = [[0.0, 0.0], [0.25, t0 * Phi + s0], [0.75, sc], [1.0, U_end]]
    cfg = composite_deck(
        tmp_path,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=20,
        output_fields=("displacement", "stress", "interface_z"),
    )
    _manager(cfg).run()
    U, sigma, z = [0.0], [0.0], []
    for fields in _steps(tmp_path / "out"):
        U.append(float(fields["displacement"][:, 0].max()))
        sigma.append(float(fields["stress"][5, :, 0].mean()))
        z.append(float(fields["interface_z"][2].min()))
    U, sigma = np.asarray(U), np.asarray(sigma)
    assert z[-1] == pytest.approx(1.0, abs=1e-12), z
    assert abs(sigma[-1]) < 1.0e-9 * t0, sigma[-1]
    work = float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(U)))
    # Measured: work - Gc = -8.9e-16 Gc, final stress 0, z = 1.
    assert work == pytest.approx(G, rel=1.0e-9), (work, G)


def test_mode_two_path_and_exact_rollback(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """Shear path into softening; then a rejected trial is rolled back exactly."""
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    shear = dict(WEAK, t0t=25.0e6, GIIc=120.0)
    table = [[0.0, 0.0], [1.0, 9.0e-6]]
    cfg = composite_deck(
        tmp_path,
        interface=shear,
        dirichlet=simple_shear_bcs({"type": "tabular", "table": table}),
        n_steps=12,
        rtol=1.0e-12,
        output_fields=("displacement", "stress", "interface_z", "interface_s"),
    )
    manager = _manager(cfg)
    manager.run()

    Phi_s = H * (2 / (E0 / 2) + C / (E0 / 2) + (1 - C) / (E1 / 2) + 3 / (E1 / 2))
    z_n, worst = 0.0, 0.0
    for fields in _steps(tmp_path / "out"):
        U = float(fields["displacement"][:, 1].max())
        tau, s, z = _laminate_step(U, z_n, Phi_s, shear["t0t"], shear["GIIc"], WEAK["eta_shape"])
        worst = max(worst, np.abs(fields["stress"][..., 3] - tau).max() / shear["t0t"])
        np.testing.assert_allclose(fields["interface_z"][2], z, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(
            np.abs(fields["interface_s"][2, :, 1:]).sum(axis=-1), s, rtol=1e-10
        )
        z_n = z
    assert z_n > 0.5
    # Measured 2.8e-14 of t0t over the 12 steps (z reaches 0.998).
    assert worst < 1.0e-9, worst

    # A rejected trial: a far displacement runs the local solves (trial damage grows), then the
    # strategy restores its snapshot. The committed damage and the re-solved state are bitwise
    # those before the trial.
    strategy = manager.strategy
    op = strategy._mech_op
    (pair,) = op.composite_integrators
    sim = strategy._sim
    z_before = pair.accepted_damage().copy()
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    stress_before = sim.Stress.to_numpy().copy()
    force_before = sim.Force.to_numpy().copy()

    def rejected():
        far = sim.Displacement.to_numpy() * 3.0
        sim.Displacement.from_numpy(far)
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        assert pair.interface_outputs()["interface_z"].min() > z_before.max()
        raise RuntimeError("trial rejected")

    with pytest.raises(RuntimeError, match="trial rejected"):
        strategy._run_material_trial(rejected)
    np.testing.assert_array_equal(pair.accepted_damage(), z_before)
    op.assemble_residual(sim.Displacement, sim, sim.Force)
    np.testing.assert_array_equal(sim.Stress.to_numpy(), stress_before)
    np.testing.assert_array_equal(sim.Force.to_numpy(), force_before)
    assert any(
        name.startswith("composite_local_failure_region_4") for name in op.trial_state_fields()
    )


def test_newton_converges_quadratically_on_a_mixed_mode_interface(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """An oblique cut makes the opening mixed mode, so the local law is genuinely nonlinear.

    On a plane normal to the bar the envelope is linear in the separation and Newton lands in
    one iteration; here the tilted plane couples normal and shear opening through
    ``q = sqrt((s_n/s0n)^2 + (s_t/s0t)^2)``.
    """
    from _helpers.composite_boxel_column import BLOCK

    n = 6
    axes = [(np.arange(k) + 0.5) / BLOCK for k in (n * BLOCK, BLOCK, BLOCK)]
    X, _Y, Z = np.meshgrid(*axes, indexing="ij")
    labels = np.where(X + 0.35 * Z < 2.9, 0, 1).astype(np.int64)
    _mesh, geom = write_specimen(tmp_path, labels)
    assert list(geom.kind) == [0, 0, 1, 0, 0, 0]
    assert abs(geom.normal[2, 2]) > 0.2  # tilted plane
    cfg = composite_deck(
        tmp_path,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": [[0.0, 0.0], [1.0, 6.0e-6]]}),
        n_steps=8,
        rtol=1.0e-12,
        output_fields=("interface_z",),
    )
    cfg["solver"]["mechanical"]["load_predictor"] = "none"
    cfg["debug"] = {"solver_iteration_csv": str(tmp_path / "newton.csv")}
    _manager(cfg).run()
    z_end = list(_steps(tmp_path / "out"))[-1]["interface_z"]
    assert z_end[2].max() > 0.5

    # The residual drops quadratically on the softening steps.
    with open(tmp_path / "newton.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_step: dict[str, list[dict]] = {}
    for row in rows:
        by_step.setdefault(row["step"], []).append(row)
    rates = []
    for step_rows in by_step.values():
        norms = [float(step_rows[0]["nk_initial_norm"])] + [float(r["nk_norm"]) for r in step_rows]
        for a, b, c in zip(norms, norms[1:], norms[2:], strict=False):
            if c > 1.0e-8 * norms[0] and b < a:
                rates.append(np.log(c / b) / np.log(b / a))
    assert rates, [(r["step"], r["nk_initial_norm"], r["nk_norm"], r["linear_iters"]) for r in rows]
    # Measured orders 0.82 (first iterate of the step that crosses the strength), then
    # 2.73, 1.93, 1.89, 1.90, 1.87.
    assert np.median(rates) > 1.8, rates


@pytest.mark.parametrize("load_type", ["traction", "body_force"])
def test_nodal_loads_are_carried_by_the_composite_column(
    tmp_path, fresh_taichi_cpu_runtime_per_test, load_type
):
    """1 N on each of the four end nodes of the 1 mm^2 column: sigma_xx = 4 MPa everywhere.

    Both load types are nodal forces on a node set, independent of the elements; 4 MPa is below
    the interface strength, so the plane stays closed.
    """
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    bcs = uniaxial_strain_bcs(0.0)[:-1]  # the end face is free in x
    cfg = composite_deck(tmp_path, dirichlet=bcs)
    cfg["boundary_conditions"]["loads"] = [
        {"type": load_type, "region": "right", "value": [1.0, 0.0, 0.0]}
    ]
    manager = _manager(cfg)
    manager.run()
    # The closed form is exact for this column; the bound is the Newton tolerance.
    np.testing.assert_allclose(manager.Stress.to_numpy()[..., 0], 4.0e6, rtol=1e-10)
    assert manager.strategy._mech_op.interface_output_fields()["interface_z"].max() == 0.0


def test_vtu_output_carries_the_interface_fields(tmp_path, fresh_taichi_cpu_runtime_per_test):
    from tifem.IOPost import VTUAssembler

    meshio = pytest.importorskip("meshio")
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    names = ("interface_z", "interface_s", "interface_traction")
    cfg = composite_deck(
        tmp_path,
        dirichlet=uniaxial_strain_bcs(4.0e-6),
        output_fields=("displacement", "stress", *names),
    )
    cfg["output"]["format"] = "vtu"
    manager = _manager(cfg)
    manager.run()
    manager.strategy.output_manager.close()
    out = VTUAssembler(tmp_path / "out").assemble(do_SPR=False)
    (cell_file,) = [f for f in Path(out).glob("*.vtu") if not f.name.endswith("_gp.vtu")]
    grid = meshio.read(cell_file)
    expected = manager.strategy._mech_op.interface_output_fields()
    assert expected["interface_z"][2].min() > 0.0
    for name in names:
        (cells,) = grid.cell_data[name]
        assert cells.shape[0] == 6, (name, cells.shape)
        # Cell value = mean over the Gauss points, written in f32.
        np.testing.assert_allclose(
            np.asarray(cells).reshape(6, -1),
            expected[name].mean(axis=1).reshape(6, -1),
            rtol=1e-6,
            atol=1e-30,
        )


@pytest.mark.parametrize("cutback", [False, True])
def test_a_failed_local_newton_rolls_the_step_back(
    tmp_path, fresh_taichi_cpu_runtime_per_test, monkeypatch, cutback
):
    """A real local failure: the surface-jump Newton is capped at one iteration.

    One step from rest into softening. Every local solve then ends unconverged (status 1), the
    integrator raises its device flag, the residual norm raises ``InvalidResidual`` for that
    flag, and the strategy restores the accepted state. Without cutback the run stops with the
    composite-boxel failure message; with cutback the step is retried at smaller increments
    until the cut-back floor, then stops with the same reason. Nothing is committed.
    """
    import tifem.FE_integrators.FE_integrator_Disp_CompositeBoxel as integrator_module
    from tisolvers.utils.partials import InvalidResidual

    real_solver = integrator_module.LocalCZMDeviceSolver
    monkeypatch.setattr(
        integrator_module,
        "LocalCZMDeviceSolver",
        lambda *args, **kwargs: real_solver(*args, max_iter=1, **kwargs),
    )
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    cfg = composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(4.0e-6), cutback=cutback)
    if cutback:
        cfg["solver"]["time"]["cutback"]["max_cuts"] = 2
    else:
        cfg["solver"]["time"]["cutback"] = {"enabled": False}
    manager = _manager(cfg)
    reason = (
        "the local surface-jump solve did not converge at a Gauss point of the composite "
        "boxels of pair region 4"
    )
    with pytest.raises(RuntimeError, match=reason) as failure:
        manager.run()
    op = manager.strategy._mech_op
    (pair,) = op.composite_integrators
    flags = list(op.trial_state_fields())
    if cutback:
        assert "below the cut-back floor" in str(failure.value)
    else:
        cause = failure.value.__cause__
        assert isinstance(cause, InvalidResidual), cause
        assert flags[cause.flag_index] == "composite_local_failure_region_4"
    np.testing.assert_array_equal(pair.accepted_damage(), 0.0)
    assert set(np.unique(pair.status())) == {1}  # STATUS_NOT_CONVERGED


def test_commit_refuses_a_failed_local_solve(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """The commit re-solves at the accepted displacement and checks the flag before writing."""
    write_specimen(tmp_path, column_labels(6, 2.0 + C))
    manager = _manager(composite_deck(tmp_path, dirichlet=uniaxial_strain_bcs(1.0e-6)))
    manager.run()
    composite = manager.strategy._mech_op.composite
    (pair,) = composite.groups
    z_before = pair.accepted_damage().copy()
    sim = manager.strategy._sim
    # Four times the elastic end displacement crosses the interface strength.
    sim.Displacement.from_numpy(sim.Displacement.to_numpy() * 4.0)
    composite.solver.max_iter = 1
    pair.failure[None] = 0
    with pytest.raises(RuntimeError, match="interface state was not committed"):
        composite.commit_step()
    np.testing.assert_array_equal(pair.accepted_damage(), z_before)


def test_two_interfaces_with_a_flipped_plus_phase_follow_the_series_laminate(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """Three phases, two pair elements (one with phase 1 as the plus side of the 0|1 pair).

    Elastic, below the strengths: ``U = sigma (Phi + 2 / K)``, one interface compliance per
    plane, whatever side is called plus.
    """
    E2 = 70.0e9
    labels = column_labels(6, 2.0 + C)
    labels[18:] = 2  # phase 2 from x = 4.5 h
    write_specimen(tmp_path, labels, pairs=[(1, 0)])
    U = 2.0e-6
    cfg = composite_deck(
        tmp_path,
        phases=(0, 1, 2),
        moduli={0: E0, 1: E1, 2: E2},
        dirichlet=uniaxial_strain_bcs(U),
    )
    manager = _manager(cfg)
    manager.run()
    assert len(manager.strategy._mech_op.composite_integrators) == 2
    Phi = H * (2 / E0 + C / E0 + (1 - C) / E1 + 1 / E1 + 0.5 / E1 + 0.5 / E2 + 1 / E2)
    K = _law(WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"])[0]
    sigma = U / (Phi + 2.0 / K)
    assert sigma < WEAK["t0n"]
    # The closed form is exact for this column; the bound is the Newton tolerance.
    np.testing.assert_allclose(manager.Stress.to_numpy()[..., 0], sigma, rtol=1e-10)


# ---------------------------------------------------------------- one interface card per pair

E2 = 70.0e9
#: Second and third laws: K = 5.1e14 / 6.0e14 Pa/m, sc = 8.9e-6 / 1.0e-5 m.
MID = {"t0n": 45.0e6, "t0t": 45.0e6, "GIc": 200.0, "GIIc": 200.0, "eta_shape": 0.99}
STRONG = {"t0n": 60.0e6, "t0t": 60.0e6, "GIc": 300.0, "GIIc": 300.0, "eta_shape": 0.99}


def _three_phase_column(tmp_path):
    """Phases 0 | 1 | 2 along x: element 2 cut 0|1 at c = 0.75, element 4 cut 1|2 at c = 0.5."""
    labels = column_labels(6, 2.0 + C)
    labels[18:] = 2
    write_specimen(tmp_path, labels)
    return H * (2 / E0 + C / E0 + (1 - C) / E1 + 1 / E1 + 0.5 / E1 + 0.5 / E2 + 1 / E2)


@pytest.mark.parametrize(
    ("cards", "soft", "soft_law", "intact_law"),
    [
        # Pair (0, 1) is the weak one; (1, 2) keeps its own stronger card.
        ([dict(WEAK, pair=[1, 0]), dict(MID, pair=[1, 2])], 2, WEAK, MID),
        # Pair (1, 2) takes the default card and is now the weaker one.
        ([dict(STRONG, pair=[0, 1]), dict(MID, pair="default")], 4, MID, STRONG),
    ],
    ids=["listed_pairs", "default_card"],
)
def test_each_pair_peaks_and_dissipates_by_its_own_card(
    tmp_path, fresh_taichi_cpu_runtime_per_test, cards, soft, soft_law, intact_law
):
    """Two Chen laws in one column loaded in mode I to the separation of the weaker plane.

    In series both planes carry the same stress. Before the peak ``U = sigma (Phi + 1/K_a +
    1/K_b)`` with each plane's own stiffness. The weaker plane peaks at its own ``t0`` at
    ``U_p = t0 (Phi + 1/K_other) + s0``; it then softens while the other plane unloads
    elastically (its damage stays zero), and at its ``sc`` the stress is zero. The response is
    piecewise linear with kinks at step ends, so the trapezoidal work is the dissipation of the
    weaker plane, its own ``Gc`` (per unit cut area, the column cross-section).
    """
    Phi = _three_phase_column(tmp_path)
    t0, G, eta = soft_law["t0n"], soft_law["GIc"], soft_law["eta_shape"]
    K_soft, s0, sc = _law(t0, G, eta)
    K_other = _law(intact_law["t0n"], intact_law["GIc"], intact_law["eta_shape"])[0]
    U_peak = t0 * (Phi + 1.0 / K_other) + s0
    table = [[0.0, 0.0], [0.4, U_peak], [0.8, sc], [1.0, 1.1 * sc]]
    cfg = composite_deck(
        tmp_path,
        phases=(0, 1, 2),
        moduli={0: E0, 1: E1, 2: E2},
        interface=None,
        dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
        n_steps=20,
        output_fields=("displacement", "stress", "interface_z"),
    )
    cfg["composite_boxel"]["interface"] = cards
    manager = _manager(cfg)
    manager.run()

    integrators = {i.binding.region: i for i in manager.strategy._mech_op.composite_integrators}
    assert sorted(integrators) == [4, 7]
    soft_region = 4 if soft == 2 else 7
    for region, integrator in integrators.items():
        law = soft_law if region == soft_region else intact_law
        assert (integrator.params.t0n, integrator.params.GIc) == (law["t0n"], law["GIc"])
    other = 4 if soft == 2 else 2

    U, sigma, z_soft, z_other = [0.0], [0.0], [], []
    for fields in _steps(tmp_path / "out"):
        U.append(float(fields["displacement"][:, 0].max()))
        sigma.append(float(fields["stress"][0, :, 0].mean()))
        z_soft.append(fields["interface_z"][soft])
        z_other.append(fields["interface_z"][other])
    U, sigma = np.asarray(U), np.asarray(sigma)
    # Elastic prefix with both planes' compliances.
    K_a, K_b = K_soft, K_other
    np.testing.assert_allclose(sigma[1:5], U[1:5] / (Phi + 1 / K_a + 1 / K_b), rtol=1e-9)
    # Peak at the weaker card's strength, reached at the step U = U_peak.
    assert int(np.argmax(sigma)) == 8
    assert sigma.max() == pytest.approx(t0, rel=1e-9)
    # The other plane never damages; the weaker one separates fully.
    assert max(float(z.max()) for z in z_other) == 0.0
    assert float(z_soft[-1].min()) == pytest.approx(1.0, abs=1e-12)
    assert abs(sigma[-1]) < 1.0e-9 * t0
    work = float(np.sum(0.5 * (sigma[1:] + sigma[:-1]) * np.diff(U)))
    assert work == pytest.approx(G, rel=1.0e-9), (work, G)


def test_a_uniform_list_is_bitwise_the_single_card(tmp_path, fresh_taichi_cpu_runtime_per_test):
    """The same law given once, per pair, or as the default gives bitwise identical runs."""
    import shutil

    Phi = _three_phase_column(tmp_path)
    K, s0, sc = _law(WEAK["t0n"], WEAK["GIc"], WEAK["eta_shape"])
    table = [[0.0, 0.0], [0.5, WEAK["t0n"] * (Phi + 1 / K) + s0], [1.0, 0.5 * sc]]
    variants = {
        "single": dict(WEAK),
        "listed": [dict(WEAK, pair=[0, 1]), dict(WEAK, pair=[2, 1])],
        "default": [dict(WEAK, pair="default")],
    }
    results = {}
    for name, interface in variants.items():
        cfg = composite_deck(
            tmp_path,
            phases=(0, 1, 2),
            moduli={0: E0, 1: E1, 2: E2},
            dirichlet=uniaxial_strain_bcs({"type": "tabular", "table": table}),
            n_steps=8,
            output_fields=("displacement", "stress", "interface_z", "interface_s"),
        )
        cfg["composite_boxel"]["interface"] = interface
        _manager(cfg).run()
        results[name] = list(_steps(tmp_path / "out"))
        shutil.rmtree(tmp_path / "out")
    assert max(float(s["interface_z"].max()) for s in results["single"]) > 0.0
    for name in ("listed", "default"):
        assert len(results[name]) == len(results["single"])
        for got, ref in zip(results[name], results["single"], strict=True):
            assert got.keys() == ref.keys()
            for key in ref:
                np.testing.assert_array_equal(got[key], ref[key], err_msg=f"{name}: {key}")


def test_a_present_pair_without_card_is_refused_at_build(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """The operator factory reports the route's error (wrapped) before building any kernel."""
    _three_phase_column(tmp_path)
    cfg = composite_deck(
        tmp_path, phases=(0, 1, 2), moduli={0: E0, 1: E1, 2: E2}, dirichlet=uniaxial_strain_bcs(0.0)
    )
    cfg["composite_boxel"]["interface"] = [dict(WEAK, pair=[0, 1]), dict(MID, pair=[2, 3])]
    with pytest.raises(RuntimeError, match=r"no card for phase pair \[1, 2\] and no 'default'"):
        _manager(cfg)


def test_a_listed_pair_absent_from_the_geometry_is_refused_at_build(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    """A card for a pair no element joins is most likely a typo; a default card never is."""
    _three_phase_column(tmp_path)
    cfg = composite_deck(
        tmp_path, phases=(0, 1, 2), moduli={0: E0, 1: E1, 2: E2}, dirichlet=uniaxial_strain_bcs(0.0)
    )
    cfg["composite_boxel"]["interface"] = [
        dict(WEAK, pair=[0, 1]),
        dict(MID, pair=[3, 0]),
        dict(STRONG, pair="default"),
    ]
    with pytest.raises(RuntimeError, match=r"lists phase pair\(s\) \[\[0, 3\]\] that no element"):
        _manager(cfg)

"""``mesh.cohesive_tangent_variant: exact`` through the manager.

Two HEX8 blocks bonded by one quad4 interface (``_helpers.cohesive_two_blocks``), the top face
moved in opening and shear at once, so the interface softens in mixed mode. The blocks are stiffer
than the softening slope of the interface, so the path is stable, but not by much: Newton's
method then depends on the interface tangent. Both variants reach the same solution at every
step; the exact one in fewer iterations.
"""

import gc

import numpy as np
import pytest
from _helpers.cohesive_two_blocks import build_two_block_manager, cohesive_card, two_block_raw
from _helpers.roller_decks import elastic, fixed, ramp, sim_of

STEPS = 8
TRAVEL_N, TRAVEL_S = 1.4e-5, 1.6e-5  # of the top face at the end [m]
#: Newton's absolute tolerance [N]: 3e-9 of the peak force, and ten times the round-off of the
#: opening (a difference of coordinates of order 1 m) times the penalty stiffness.
ATOL = 1.0e-1
PEAK_FORCE = 3.0e7  # sigma_n times the unit area [N]
MODULUS = 2.0e13  # a test value: the softening slope stays below the stiffness of the blocks


def _raw(
    tmp_path,
    variant,
    linear_solver="direct",
    *,
    storage="assembled",
    preconditioner=None,
    law="bk",
    eta_visc=0.0,
    shear=True,
    steps=STEPS,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    card = cohesive_card()
    card["Cohesive"].update(law=law, bk_eta=1.45, K_s=0.4e14, eta_visc=eta_visc)
    top = [fixed("top", ("z",), ramp(0.0, TRAVEL_N))]
    if shear:
        top += [fixed("top", ("x",), ramp(0.0, TRAVEL_S)), fixed("top", ("y",))]
    raw = two_block_raw(
        tmp_path,
        # Without shear also no lateral strain: the clamped and the loaded face would hold it
        # differently, and the interface would slide.
        materials=[elastic(0, [1, 2], MODULUS, nu=0.2 if shear else 0.0), card],
        dirichlet=[fixed("bottom"), *top],
        rtol=1.0e-10,
        atol=ATOL,
        n_steps=steps,
        total=1.0,
        dt=1.0 / steps,
    )
    if variant is not None:
        raw["mesh"]["cohesive_tangent_variant"] = variant
    raw["mesh"]["cohesive_tangent"] = storage
    mech = raw["solver"]["mechanical"]
    mech["linear_solver"] = linear_solver
    mech["maxiter"] = 200
    if preconditioner is None:
        preconditioner = "none" if linear_solver == "direct" else "diagonal"
    mech["preconditioner"] = preconditioner
    return raw


def _run(raw):
    """March the deck; the displacement, damage, Newton count and residual norms of each step."""
    gc.collect()
    manager = build_two_block_manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    strategy._solver_diag_enabled = True  # one row per Newton iteration
    sim = sim_of(manager)
    out = {"u": [], "damage": [], "iterations": [], "norms": []}
    for step in range(raw["solver"]["time"]["n_steps"]):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        out["u"].append(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64).copy())
        out["damage"].append(sim.cohesive_element.damage.to_numpy().copy())
        out["iterations"].append(int(result.iterations))
        # The thermal stagger takes one linear solve per pass and has no Newton rows.
        rows = getattr(strategy, "_last_newton_diagnostics", {}).get("rows", [])
        out["norms"].append(
            [float(row["nk_initial_norm"]) for row in rows[:1]]
            + [float(row["nk_norm"]) for row in rows]
        )
    out["u"], out["damage"] = np.array(out["u"]), np.array(out["damage"])
    return out


def _assert_same_solution(run, reference, rtol=1.0e-7):
    scale = np.abs(reference["u"]).max()
    np.testing.assert_allclose(run["u"], reference["u"], rtol=0.0, atol=rtol * scale)
    np.testing.assert_allclose(run["damage"], reference["damage"], rtol=0.0, atol=10.0 * rtol)


def _orders(norms):
    """``log(r2 / r1) / log(r1 / r0)`` of successive residual norms that are above ``ATOL``."""
    norms = [n for n in norms if n > ATOL]
    return [
        np.log(r2 / r1) / np.log(r1 / r0)
        for r0, r1, r2 in zip(norms, norms[1:], norms[2:], strict=False)
    ]


pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")


@pytest.mark.parametrize("linear_solver", ["direct", "gmres"])
@pytest.mark.parametrize(("law", "eta_visc"), [("bk", 0.0), ("bk", 0.02), ("bilinear", 0.0)])
def test_exact_takes_fewer_iterations_to_the_same_solution(tmp_path, law, eta_visc, linear_solver):
    options = {"law": law, "eta_visc": eta_visc}
    symmetric = _run(_raw(tmp_path / "s", "symmetric", linear_solver, **options))
    exact = _run(_raw(tmp_path / "e", "exact", linear_solver, **options))
    _assert_same_solution(exact, symmetric)
    assert exact["damage"][-1].max() > 0.9
    assert sum(symmetric["iterations"]) > 2 * sum(exact["iterations"])
    # Newton with the derivative is of second order; the symmetric part gains a fixed factor.
    orders = [_orders(norms) for norms in exact["norms"]]
    assert min(order for step in orders for order in step) > 1.5
    slowest = max(symmetric["norms"], key=len)
    assert (slowest[-1] / slowest[-5]) ** 0.25 > 0.05


_REFERENCE = {}


@pytest.mark.parametrize("storage", ["assembled", "matrix_free"])
@pytest.mark.parametrize(
    ("linear_solver", "preconditioner"),
    [
        ("gmres", "none"),
        ("gmres", "block_jacobi"),
        ("gmres_fused", "diagonal"),
        ("fgmres", "diagonal"),
        ("bicgstab", "diagonal"),
        ("bicgstab", "block_jacobi"),
        ("direct", "none"),
    ],
)
def test_every_admitted_solver_reaches_the_direct_solution(
    tmp_path, linear_solver, preconditioner, storage
):
    if not _REFERENCE:  # host arrays, shared by the cases
        _REFERENCE.update(_run(_raw(tmp_path / "d", "exact")))
    reference = _REFERENCE
    run = _run(
        _raw(tmp_path / "k", "exact", linear_solver, preconditioner=preconditioner, storage=storage)
    )
    _assert_same_solution(run, reference)
    assert max(run["iterations"]) <= max(reference["iterations"]) + 1


@pytest.mark.parametrize("linear_solver", ["direct", "gmres"])
def test_pure_opening_takes_the_same_iterations(tmp_path, linear_solver):
    symmetric = _run(_raw(tmp_path / "s", "symmetric", linear_solver, shear=False))
    exact = _run(_raw(tmp_path / "e", "exact", linear_solver, shear=False))
    assert exact["iterations"] == symmetric["iterations"]
    assert exact["damage"][-1].max() > 0.5
    _assert_same_solution(exact, symmetric, rtol=1.0e-10)


def test_an_unset_key_runs_the_symmetric_tangent_bit_for_bit(tmp_path):
    unset = _run(_raw(tmp_path / "u", None))
    written = _run(_raw(tmp_path / "s", "symmetric"))
    for name in ("u", "damage"):
        np.testing.assert_array_equal(unset[name], written[name])
    assert unset["norms"] == written["norms"]


def _with_regions(raw):
    raw["mesh"]["cohesive_regions"] = [
        {
            "name": "weak",
            "box": {"min": [-1.0, -1.0, -1.0], "max": [2.0, 2.0, 1.0]},
            "scale": {"strength": 0.9, "toughness": 0.8},
        }
    ]
    return raw


def _with_damage(raw):
    """AT2 damage of blocks stiff enough that their own softening keeps the path stable."""
    raw["materials"][0]["Elastic"]["E"] = 1.0e14
    raw["materials"][0]["PF_model"] = {
        "pf_type": "spall",
        "params": {"model": "at2_miehe", "Gc": 50.0, "ell": 1.0},
    }
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "pf_type": "spall",
        "solver_approach": "history",
    }
    raw["solver"]["damage"] = {"max_stagger": 200, "stagger_tol": 1.0e-8}
    return raw


def _with_thermal(raw):
    raw["materials"][1]["Physical"] = {"rho": 1.0}
    for card in raw["materials"]:
        card["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0}
    raw["physics"]["thermal"] = {
        "enabled": True,
        "coupling": "staggered",
        "initial_temperature": 300.0,
    }
    raw["solver"]["thermal"] = {"type": "implicit", "rtol": 1.0e-13, "maxiter": 2000}
    raw["solver"]["damage"] = {"max_stagger": 200}
    raw["solver"]["mechanical"]["stagger_tol"] = 1.0e-10
    return raw


@pytest.mark.parametrize("linear_solver", ["direct", "gmres"])
@pytest.mark.parametrize("extend", [_with_regions, _with_damage, _with_thermal])
def test_regions_and_staggered_couplings_keep_the_solution(tmp_path, extend, linear_solver):
    symmetric = _run(extend(_raw(tmp_path / "s", "symmetric", linear_solver)))
    exact = _run(extend(_raw(tmp_path / "e", "exact", linear_solver)))
    _assert_same_solution(exact, symmetric)
    assert exact["damage"][-1].max() > 0.9
    assert sum(symmetric["iterations"]) > 1.5 * sum(exact["iterations"])


def _path_raw(tmp_path, linear_solver, control):
    """Blocks softer than the softening interface: the prescribed travel snaps back."""
    raw = _raw(tmp_path, "exact", linear_solver)
    raw["materials"][0]["Elastic"]["E"] = 2.0e12
    raw["boundary_conditions"]["dirichlet"] = [
        fixed("bottom"),
        fixed("top", ("z",), ramp(0.0, 6.0e-5)),
        fixed("top", ("x",), ramp(0.0, 6.0e-5)),
        fixed("top", ("y",)),
    ]
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.1,
        "max_steps": 80,
        "lam_max": 1.0,
        "control": {
            "type": control,
            "plus": "iface_upper",
            "minus": "iface_lower",
            "direction": [0.6, 0.0, 0.8],
            "lambda_weight": 2.0e-5,
        },
        "predictor": "secant",
        "step_control": "iterations",
        "ds_max_factor": 1.0,
        "krylov_rtol": 1.0e-9,
        "tol_constraint": 1.0e-9,
        **({} if linear_solver == "direct" else {"krylov_restart": 60}),
    }
    return raw


def _run_path(raw, steps):
    """Load factor, damage and displacement after each step, and the corrector iterations."""
    gc.collect()
    manager = build_two_block_manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    sim = sim_of(manager)
    out = {"lam": [], "u": [], "damage": [], "iterations": [], "constraint": [], "residual": []}
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        meta = result.metadata["arc_length"]
        out["iterations"].append(int(result.iterations))
        out["constraint"].append(meta["constraint"])
        out["residual"].append(float(result.residual_norm))
        out["lam"].append(float(result.metadata["lam"]))
        out["u"].append(np.asarray(sim.Displacement.to_numpy(), dtype=np.float64).copy())
        out["damage"].append(sim.cohesive_element.damage.to_numpy().copy())
    return {k: np.array(v) for k, v in out.items()}


@pytest.mark.parametrize("control", ["indirect", "dissipation"])
def test_arc_length_follows_the_mixed_mode_snap_back(tmp_path, control):
    """The bordered solves of the path with the unsymmetric matrix, by LU and by GMRES.

    On this deck the corrector does not converge with the symmetric tangent past the peak, so
    there is no symmetric run to compare with.
    """
    direct = _run_path(_path_raw(tmp_path / "d", "direct", control), 11)
    gmres = _run_path(_path_raw(tmp_path / "g", "gmres", control), 11)
    for run in (direct, gmres):
        assert np.diff(run["lam"]).min() < 0.0  # past the limit point
        assert run["damage"][-1].max() > 0.95
        assert ("trial" in run["constraint"]) is (control == "dissipation")
        assert run["iterations"].max() <= 5
        assert run["residual"].max() < 1.0e-6 * PEAK_FORCE
    np.testing.assert_allclose(gmres["lam"], direct["lam"], rtol=1.0e-7)
    _assert_same_solution(gmres, direct)

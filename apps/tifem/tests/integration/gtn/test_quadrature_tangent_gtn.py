"""``physics.mechanics.element_tangent: quadrature`` with classical GTN cards.

The law's symmetrised modulus is kept per point, under total Lagrangian and small strain, or
its ``dP/dF`` with ``tl_tangent: consistent``. Action, diagonal and nodal blocks equal those of
the stored element tangents at flowing, elastic and partly coalesced states, for one card and
for cards of different families side by side on compact rows. A sheared porous cube takes the
same Newton iterations with both forms.
"""

import numpy as np
import pytest
from _helpers import hw_tangent as hw
from _helpers.layered_column import column_levels, column_manager
from _helpers.quadrature_tangent import TANGENTS, action, direction, excess, nodal_blocks

from tifem.FE_integrators.FE_integrator_Disp_GTN import GroupedImplicitGTNIntegrator

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.small_models,
]

SMALL, FINITE = "small_strain", "total_lagrangian"


def _products(op, sim, u, v):
    """Residual and tangent at ``u``: action, diagonal and nodal blocks."""
    sim.Displacement.from_numpy(u)
    op.assemble_residual(None, None, None)
    op.update_operator(None, {"force": True})
    return {
        "action": action(op, v),
        "diagonal": sim.GlobalDiag.to_numpy(),
        "blocks": nodal_blocks(op, len(u)),
    }


def _build_cube(directory, tangent, element, tl_tangent="symmetric", rate=0.0, **options):
    directory.mkdir()
    if element == "hex8":
        mesh = hw.write_hex8_cube(directory / "cube.inp", 2)
    else:
        mesh = hw.write_tet_cube(directory / "cube.inp", 1, quadratic=True)
    card = hw.gtn_card(0, rate_exponent=rate, local_tol_res=1e-13, local_tol_inc=1e-16)
    card["Plastic"]["edot0"] = 1.0e-6
    raw = hw.raw_config(
        mesh,
        directory,
        tl_tangent=tl_tangent,
        element_type=element,
        materials=[card],
        gtn=True,
        **options,
    )
    raw["physics"]["mechanics"]["element_tangent"] = tangent
    raw["allow_experimental"] = tangent == "quadrature"
    return hw.build(raw)


def _set_state(step, state):
    """A turned, strained and prestressed cube; returns the displacement of the step."""
    rng = np.random.default_rng(7)
    points = step.points
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * rng.standard_normal(points.shape)
    shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([3.0e8, 1.3e8, 1.7e8, 0.6e8, -0.4e8, 0.3e8])
    stress0 = stress0 + 1.5e7 * rng.standard_normal(shape)
    strain, hardened = (1.0e-4, 0.05) if state == "elastic" else (4.0e-3, 0.0)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * rng.standard_normal((3, 3)))
    peeq0 = 0.002 + hardened + 0.01 * rng.random(shape[:2])
    void_fraction0 = 0.02 + 0.08 * rng.random(shape[:2])
    if state == "coalesced":
        # Beyond coalescence, on every third point.
        void_fraction0[np.arange(void_fraction0.size).reshape(shape[:2]) % 3 == 0] = 0.24
    step.set_start(u0, stress0, peeq0, 1.0e-3)
    step.set_gtn_start(void_fraction0)
    noise = 0.03 * strain * hw.SIDE * rng.standard_normal(points.shape)
    return u0 + hw.affine_displacement(points, F) - hw.affine_displacement(points, F_n) + noise


@pytest.mark.parametrize(
    ("element", "tl_tangent"), [("hex8", "symmetric"), ("tet10", "consistent")]
)
def test_one_card_equals_the_stored_tangent(tmp_path, element, tl_tangent):
    states = ("flowing", "elastic", "coalesced")
    results = []
    for tangent in TANGENTS:
        step = _build_cube(tmp_path / tangent, tangent, element, tl_tangent)
        op, sim = step.operator, step.sim
        products = {}
        for state in states:
            u = _set_state(step, state)
            products[state] = _products(op, sim, u, direction(step.points))
            flowing = np.mean(sim.PEEQ.to_numpy() > sim.PEEQ0.to_numpy())
            assert flowing == 0.0 if state == "elastic" else flowing > 0.9, state
        results.append(products)
        if tangent == "quadrature":
            assert getattr(sim, "Ktangent", None) is None
            assert not hasattr(op.integrator, "_tl_Cmat")
    for state in states:
        for name, reference in results[0][state].items():
            assert excess(results[1][state][name], reference) <= 1.0, (state, name)
    assert excess(results[1]["flowing"]["action"], results[1]["elastic"]["action"]) > 1.0e6


_ELASTIC = {"type": "Elastic", "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0}}
_POWERLAW = {
    "type": "PowerLawModel",
    "Elastic": {"E": 2.4e5, "nu": 0.33, "rho": 5000.0},
    "Plastic": {
        "sigma0": 160.0,
        "eps0": 1e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.3,
        "T_melt": 1800.0,
    },
    "Thermal": {"specific_heat": 0.05, "QT_factor": 0.9},
}


def _porous(sigma0, f0):
    return {
        **_POWERLAW,
        "Plastic": {**_POWERLAW["Plastic"], "sigma0": sigma0, "m": 0.0, "k": 0.0},
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.12,
            "ff": 0.25,
            "initial_void_fraction": f0,
            "f_N": 0.0,
            "update_flag": "implicit",
        },
    }


_CARDS = {7: _ELASTIC, 55: _porous(300.0, 0.01), 101: _POWERLAW, 31: _porous(420.0, 0.04)}


@pytest.mark.parametrize(
    ("formulation", "element", "allocation"),
    [(FINITE, "hex8", "compact"), (SMALL, "hex8", "compact"), (SMALL, "hex20", "global")],
)
def test_cards_side_by_side_equal_the_stored_tangent(tmp_path, formulation, element, allocation):
    """One element each of an elastic, a plastic and two porous cards, after an accepted step."""
    owners = tuple(_CARDS)
    held = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
    results = []
    for tangent in TANGENTS:
        dirichlet = [held] + [
            {
                "field": "displacement",
                "region": name,
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": 0.008 * height,
                    "t_start": 0.0,
                    "t_end": 0.02,
                },
            }
            for name, height in column_levels(owners, element)
        ]
        sim = column_manager(
            tmp_path / tangent,
            _CARDS,
            owners,
            analysis="quasi_static",
            formulation=formulation,
            dirichlet=dirichlet,
            time={"total": 0.02, "dt": 0.01},
            mechanical={"rtol": 1e-10, "atol": 1e-10, "load_predictor": "none", "maxiter": 40},
            mechanics={"element_tangent": tangent},
            damage={"enabled": True, "model": "gtn"},
            allocation=allocation,
            element=element,
            allow_experimental=tangent == "quadrature",
        )
        op = sim.components.fe_operators["mechanical"]
        kinds = [isinstance(g.integrator, GroupedImplicitGTNIntegrator) for g in op.group_operators]
        assert sorted(kinds) == [False, False, True, True]
        sim.strategy.initialize()
        assert sim.strategy._advance().converged
        points = sim.position.to_numpy()
        noise = 1.0e-3 * np.random.default_rng(3).standard_normal(points.shape)
        u = sim.Displacement.to_numpy() + 0.004 * points * [0.0, 0.0, 1.0] + noise
        results.append(_products(op, sim, u, direction(points)))
        assert np.all(sim.fields.to_original_numpy("PEEQ")[1:].max(axis=1) > 0.0)
    assert getattr(sim, "Ktangent", None) is None
    assert not any(hasattr(g.integrator, "_tl_Cmat") for g in op.group_operators)
    for name, reference in results[0].items():
        assert excess(results[1][name], reference) <= 1.0, name


def test_a_sheared_porous_cube_takes_the_same_newton_iterations(tmp_path):
    """The matrix is rate dependent, so that no flowing point starts a step on its yield
    surface, where round-off would choose the first tangent."""

    def ramp(end):
        return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": 2.0}

    values = {"x": ramp(0.03 * hw.SIDE), "y": 0.0, "z": ramp(0.01 * hw.SIDE)}
    dirichlet = [
        {"field": "displacement", "region": "bottom", "components": ["x", "y", "z"], "value": 0.0},
        *(
            {"field": "displacement", "region": "top", "components": [c], "value": value}
            for c, value in values.items()
        ),
    ]
    runs = []
    for tangent in TANGENTS:
        step = _build_cube(
            tmp_path / tangent,
            tangent,
            "hex8",
            rate=0.02,
            dirichlet=dirichlet,
            time={"total": 2.0, "n_steps": 2, "dt": 1.0},
            mechanical={"rtol": 1.0e-9, "atol": 1.0e-6, "maxiter": 60},
        )
        strategy, iterations = step.manager.strategy, []
        strategy.initialize()
        for _ in range(2):
            result = strategy._advance()
            strategy._time, strategy._step_count = result.time, result.step
            assert result.converged, (tangent, result)
            iterations.append(result.iterations)
        names = ("Displacement", "PEEQ", "VolFrc")
        runs.append((iterations, {n: getattr(step.sim, n).to_numpy() for n in names}))
    assert runs[1][0] == runs[0][0]
    assert runs[0][1]["PEEQ"].max() > 0.01
    for name, reference in runs[0][1].items():
        assert excess(runs[1][1][name], reference, rtol=1.0e-6) <= 1.0, name

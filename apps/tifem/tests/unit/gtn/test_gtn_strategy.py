"""GTN strategies: orchestrator routing, demo-04 integrator selection, and the
quasi-static GTN strategy's output fields and no-phase-field-stagger guard."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import _select_integrator_class
from tifem.Sim_managers.strategies import (
    ExplicitDynamicGTNStrategy,
    QuasiStaticGTNStrategy,
    SolveStrategyOrchestrator,
)

_DEMO04_CONFIG = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "fem"
    / "demos"
    / "04_gtn_round_bar"
    / "config.yaml"
)


def _make_config(
    *,
    n_steps: int = 10,
    total: float = 1.0,
    max_newton: int = 50,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> SimpleNamespace:
    """SimConfig-like namespace for a quasi-static GTN run (local damage, no PF block)."""
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=total / max(n_steps, 1),
                n_steps=n_steps,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                maxiter=max_newton,
                rtol=rtol,
                atol=atol,
            ),
            damage=None,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="quasi_static",
            ),
            damage=SimpleNamespace(
                enabled=True,
                model="gtn",
                pf_type=None,
                solver_approach="history",
                initial_damage=None,
            ),
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_qs_gtn",
            frequency=100,
            fields=["displacement"],
            format="npy",
        ),
        materials=[SimpleNamespace(Plastic=object(), GTN=object())],
    )


def _make_sim(
    *,
    dim: int = 3,
    n_nodes: int = 8,
    n_gp: int = 8,
    has_gtn_fields: bool = True,
) -> MagicMock:
    sim = MagicMock()

    for attr, shape in [
        ("Displacement", (n_nodes, dim)),
        ("Stress", (n_nodes, 6)),
        ("Strain", (n_nodes, 6)),
        ("PEEQ", (n_gp,)),
    ]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros(shape)
        setattr(sim, attr, field)

    force_field = MagicMock()
    force_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.Force = force_field

    du_field = MagicMock()
    du_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.dU = du_field

    if has_gtn_fields:
        for attr in ("VolFrc", "Hydro", "Fstar"):
            gtn_field = MagicMock()
            gtn_field.to_numpy.return_value = np.zeros(n_gp)
            setattr(sim, attr, gtn_field)

    return sim


def _make_components(
    sim: MagicMock,
    *,
    has_pf: bool = False,
) -> SimpleNamespace:
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops: dict = {"mechanical": mech_op}
    if has_pf:
        fe_ops["phase_field"] = MagicMock()

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=SimpleNamespace(),
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=MagicMock(),
            damage=None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


def _orchestrator_config(analysis_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(analysis_type=analysis_type),
            damage=SimpleNamespace(enabled=True, model="gtn"),
            thermal=None,
        ),
        solver=SimpleNamespace(
            time=SimpleNamespace(total=1.0, dt=0.1, n_steps=10, cfl_factor=0.8, adaptive=False),
            mechanical=SimpleNamespace(type="newton_krylov", maxiter=50, rtol=1e-8, atol=1e-10),
            damage=None,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_orch", frequency=100, fields=["displacement"], format="npy"
        ),
    )


def _empty_components() -> SimpleNamespace:
    return SimpleNamespace(
        fe_operators={},
        time_bcs=[],
        solvers=SimpleNamespace(linear=None, nonlinear=None, damage=None, thermal=None),
        materials={},
    )


def test_orchestrator_creates_quasi_static_gtn_strategy():
    strategy = SolveStrategyOrchestrator.create(
        _orchestrator_config("quasi_static"), _empty_components()
    )
    assert isinstance(strategy, QuasiStaticGTNStrategy)


def test_orchestrator_rejects_implicit_dynamic_gtn():
    with pytest.raises(ValueError, match="Unsupported physics combination"):
        SolveStrategyOrchestrator.create(
            _orchestrator_config("implicit_dynamic"), _empty_components()
        )


def test_explicit_dynamic_gtn_maps_to_explicit_gtn_strategy():
    strategy_cls = SolveStrategyOrchestrator._STRATEGY_MAP[("explicit_dynamic", "gtn")]
    assert strategy_cls is ExplicitDynamicGTNStrategy


def test_demo04_config_selects_gtn_integrator():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cfg = SimConfig.model_validate(yaml.safe_load(_DEMO04_CONFIG.read_text(encoding="utf-8")))
    assert _select_integrator_class(cfg) == "disp_gtn"


def test_output_fields_include_gtn_fields_as_arrays():
    strategy = QuasiStaticGTNStrategy(_make_config(), _make_components(_make_sim()))
    strategy.initialize()
    fields = strategy._get_output_fields()
    for key in ("volfrc", "peeq", "hydro", "fstar"):
        assert isinstance(fields[key], np.ndarray), key


def test_output_fields_skip_gtn_fields_missing_on_sim():
    sim = _make_sim(has_gtn_fields=False)
    # A bare MagicMock auto-creates attributes; delete them so hasattr() is False.
    for attr in ("VolFrc", "Hydro", "Fstar"):
        delattr(sim, attr)
    strategy = QuasiStaticGTNStrategy(_make_config(), _make_components(sim))
    strategy.initialize()
    fields = strategy._get_output_fields()
    assert "displacement" in fields
    assert {"volfrc", "hydro", "fstar"}.isdisjoint(fields)


def test_gtn_config_has_no_phase_field_stagger():
    strategy = QuasiStaticGTNStrategy(_make_config(), _make_components(_make_sim()))
    strategy.initialize()
    assert strategy._pf_op is None


def test_initialize_rejects_phase_field_operator():
    strategy = QuasiStaticGTNStrategy(_make_config(), _make_components(_make_sim(), has_pf=True))
    with pytest.raises(RuntimeError, match=r"(?i)(phase.field|GTN|stagger)"):
        strategy.initialize()


def test_output_fields_include_stress_triaxiality():
    strategy = QuasiStaticGTNStrategy(_make_config(), _make_components(_make_sim()))
    strategy.initialize()
    fields = strategy._get_output_fields()
    assert fields["triaxiality"].shape == fields["stress"].shape[:-1]
    assert np.all(np.isfinite(fields["triaxiality"]))


@pytest.mark.parametrize(
    ("stress", "expected"),
    [
        ([100.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0 / 3.0),  # uniaxial tension
        ([-100.0, 0.0, 0.0, 0.0, 0.0, 0.0], -1.0 / 3.0),  # uniaxial compression
        ([100.0, 100.0, 0.0, 0.0, 0.0, 0.0], 2.0 / 3.0),  # equibiaxial tension
        ([0.0, 0.0, 0.0, 50.0, 0.0, 0.0], 0.0),  # pure shear (tensor component)
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0),  # stress-free
    ],
)
def test_stress_triaxiality_closed_forms(stress, expected):
    from tifem.Sim_managers.strategies._gtn_output import stress_triaxiality

    eta = stress_triaxiality(np.array([[stress]]))
    assert eta.shape == (1, 1)
    np.testing.assert_allclose(eta[0, 0], expected, rtol=1e-12, atol=1e-15)


def test_stress_triaxiality_hydrostatic_is_finite():
    from tifem.Sim_managers.strategies._gtn_output import stress_triaxiality

    eta = stress_triaxiality(np.array([[1.0e8, 1.0e8, 1.0e8, 0.0, 0.0, 0.0]]))
    assert np.isfinite(eta).all() and eta[0] > 1.0e6

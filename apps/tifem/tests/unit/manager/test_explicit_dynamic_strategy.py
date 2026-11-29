"""ExplicitDynamicStrategy time step and mass guards.

dt = min(dt_mech, dt_damage) with dt_damage = cfl_factor * eta_t * h_min^2 / (C * 2 * b_t^2);
lumped mass comes only from the operator's compute_lumped_mass and must be finite and
positive; the CFL wave speed falls back to the material card's Physical density.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import (
    MaterialConfig,
    NeoHookeanParams,
    PhysicalParams,
)
from tifem.Sim_managers.factories.component_factory import (
    _assert_density_resolved_for_dynamics,
    _first_positive,
)
from tifem.Sim_managers.strategies.explicit_dynamic import (
    _DAMAGE_CFL_C,
    ExplicitDynamicStrategy,
)

STEEL_RHO = 7850.0
E_STEEL = 200.0e9
NU_STEEL = 0.3


def _make_sim(*, h_min: float = 0.01, dim: int = 3, n_nodes: int = 8) -> MagicMock:
    """Mock sim exposing ``h_min``, a fixed ``compute_dt_CFL`` = 1e-5, a positive ``Mass``
    and the fields ``initialize`` touches."""
    sim = MagicMock()
    sim.h_min = h_min
    sim.debug = SimpleNamespace(step_diagnostics_csv=None)
    for name in ["Displacement", "Displacement0", "Velocity", "Velocity0", "Acceleration"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)
    sim.Mass.to_numpy.return_value = np.ones(n_nodes)
    sim.compute_dt_CFL.return_value = 1e-5
    sim.lumped_mass_matrix = MagicMock()
    return sim


def _pf_material(*, ell: float, mat_id: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        id=mat_id,
        PF_model=SimpleNamespace(
            pf_type="spall",
            params=SimpleNamespace(model="canonical", ell=ell, b=None),
        ),
    )


def _make_config(
    *,
    cfl_factor: float = 0.8,
    eta_t: float | None = 1.0,
    ell: float | None = 1.0,
    damage_enabled: bool = True,
) -> SimpleNamespace:
    if eta_t is None and not damage_enabled:
        damage = None
    else:
        damage = SimpleNamespace(
            enabled=damage_enabled,
            model="phase_field",
            pf_viscosity=0.0 if eta_t is None else eta_t,
        )
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=1.0, dt="auto", n_steps=None, cfl_factor=cfl_factor, adaptive=False
            ),
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(enabled=True, analysis_type="explicit_dynamic"),
            damage=damage,
            thermal=None,
        ),
        materials=None if ell is None else [_pf_material(ell=ell)],
        output=SimpleNamespace(
            directory="/tmp/explicit_damage_cfl",
            frequency=100,
            fields=["displacement"],
            format="npy",
            element_dump=None,
        ),
        boundary_conditions=SimpleNamespace(dirichlet=[], initial_velocity=[]),
        restart=None,
        debug=SimpleNamespace(step_diagnostics_csv=None),
    )


def _make_components(sim: MagicMock, n_dofs: int = 24) -> SimpleNamespace:
    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.integrator = MagicMock()
    mech_op.compute_lumped_mass.return_value = np.ones(n_dofs)
    return SimpleNamespace(
        fe_operators={"mechanical": mech_op},
        time_bcs=[],
        mesh=None,
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
        bc_context=None,
    )


def _make_strategy(config, sim=None) -> ExplicitDynamicStrategy:
    """Strategy with the internal refs wired for direct helper calls."""
    sim = _make_sim() if sim is None else sim
    comp = _make_components(sim)
    strategy = ExplicitDynamicStrategy(config, comp)
    strategy._mech_op = comp.fe_operators["mechanical"]
    strategy._sim = sim
    strategy._cfl_factor = config.solver.time.cfl_factor
    return strategy


def _dt_damage(cfl_factor, eta_t, h_min, b_t):
    return cfl_factor * eta_t * h_min**2 / (_DAMAGE_CFL_C * 2.0 * b_t**2)


class TestDamageCflLimit:
    def test_dt_damage_closed_form_value(self):
        strategy = _make_strategy(
            _make_config(cfl_factor=0.8, eta_t=1.5, ell=0.7), _make_sim(h_min=0.01)
        )
        expected = _dt_damage(0.8, 1.5, 0.01, 0.7)
        assert strategy._compute_damage_cfl_dt() == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize(("nverts", "c_damage"), [(8, 6.0), (20, 12.0), (4, 8.0), (10, 8.0)])
    def test_dt_damage_uses_the_element_type_constant(self, nverts, c_damage):
        """C per element type from the eigen-scan tools/element_cfl_scan.py."""
        sim = _make_sim(h_min=0.01)
        sim.nverts = nverts
        strategy = _make_strategy(_make_config(cfl_factor=0.8, eta_t=1.5, ell=0.7), sim)
        expected = 0.8 * 1.5 * 0.01**2 / (c_damage * 2.0 * 0.7**2)
        assert strategy._compute_damage_cfl_dt() == pytest.approx(expected, rel=1e-10)

    def test_small_eta_damage_limit_governs_and_is_logged(self, caplog):
        strategy = ExplicitDynamicStrategy(
            _make_config(eta_t=1e-6), _make_components(_make_sim(h_min=0.01))
        )
        with caplog.at_level(logging.INFO):
            strategy.initialize()

        dt_damage = _dt_damage(0.8, 1e-6, 0.01, 1.0)
        assert dt_damage < 1e-5
        assert strategy.dt == pytest.approx(dt_damage, rel=1e-10)
        assert "dt_damage" in caplog.text
        assert "dt_mech" in caplog.text
        assert "damage limit governs" in caplog.text

    def test_mechanical_limit_governs_when_damage_larger(self):
        sim = _make_sim(h_min=0.01)
        sim.compute_dt_CFL.return_value = 1e-9
        strategy = ExplicitDynamicStrategy(_make_config(eta_t=10.0), _make_components(sim))
        strategy.initialize()

        assert strategy.dt == pytest.approx(1e-9, rel=1e-10)

    def test_mechanical_only_config_unchanged(self, caplog):
        config = _make_config(eta_t=None, ell=None, damage_enabled=False)
        strategy = ExplicitDynamicStrategy(config, _make_components(_make_sim()))
        with caplog.at_level(logging.INFO):
            strategy.initialize()

        assert strategy.dt == pytest.approx(1e-5, rel=1e-10)
        assert strategy._compute_damage_cfl_dt() is None
        assert "dt_damage" not in caplog.text
        assert "CFL=" in caplog.text

    def test_damage_limit_skipped_when_eta_zero(self):
        assert _make_strategy(_make_config(eta_t=0.0))._compute_damage_cfl_dt() is None

    def test_nonfinite_eta_rejected(self):
        strategy = _make_strategy(_make_config(eta_t=float("inf")))
        with pytest.raises(ValueError, match="non-finite or non-positive"):
            strategy._compute_damage_cfl_dt()

    def test_smallest_length_scale_over_materials_governs(self):
        config = _make_config()
        config.materials = [_pf_material(ell=1.0, mat_id=0), _pf_material(ell=0.5, mat_id=1)]
        strategy = _make_strategy(config)
        assert strategy._compute_damage_cfl_dt() == pytest.approx(
            _dt_damage(0.8, 1.0, 0.01, 0.5), rel=1e-10
        )

    @pytest.mark.parametrize(
        "pf_model, b_t",
        [
            pytest.param(
                SimpleNamespace(
                    pf_type="spall",
                    params=SimpleNamespace(model="zhang_spall_pfczm", ell=None, b=0.3),
                ),
                0.3,
                id="zhang-b",
            ),
            pytest.param(
                SimpleNamespace(
                    pf_type="coupled",
                    params=SimpleNamespace(
                        asb=SimpleNamespace(model="canonical", ell=2.0, b=None),
                        spall=SimpleNamespace(model="canonical", ell=0.4, b=None),
                    ),
                ),
                0.4,
                id="coupled-spall-subsection",
            ),
        ],
    )
    def test_length_scale_resolution(self, pf_model, b_t):
        config = _make_config()
        config.materials = [SimpleNamespace(id=0, PF_model=pf_model)]
        strategy = _make_strategy(config)
        assert strategy._compute_damage_cfl_dt() == pytest.approx(
            _dt_damage(0.8, 1.0, 0.01, b_t), rel=1e-10
        )


class _Field:
    def __init__(self, values):
        self._values = np.asarray(values, dtype=np.float64)

    def to_numpy(self):
        return self._values.copy()


def _bare_strategy(*, mech_op=None, sim=None, materials_cfg=(), constitutive=None):
    """Strategy built with ``__new__`` so no OutputManager writes to disk."""
    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._mech_op = mech_op
    strategy._sim = sim
    strategy._config = SimpleNamespace(materials=list(materials_cfg))
    strategy._components = SimpleNamespace(materials=constitutive or {})
    strategy._cfl_factor = 0.8
    return strategy


def _mass_strategy(operator):
    sim = SimpleNamespace(Displacement=_Field(np.zeros((2, 3))), Mass=_Field((2.0, 3.0)))
    return _bare_strategy(mech_op=operator, sim=sim)


class TestOperatorMassContract:
    def test_only_the_operator_contract_is_called(self):
        called = []

        def _compute():
            called.append("operator")
            return np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0])

        _mass_strategy(SimpleNamespace(compute_lumped_mass=_compute))._compute_lumped_mass()
        assert called == ["operator"]

    def test_missing_operator_contract_fails_before_a_step(self):
        with pytest.raises(RuntimeError, match="compute_lumped_mass"):
            _mass_strategy(SimpleNamespace())._compute_lumped_mass()

    @pytest.mark.parametrize(
        "mass, expected",
        [
            (None, "returned None"),
            (np.array([1.0]), "expected 6"),
            (np.array([1.0, np.nan]), "non-finite"),
            (np.array([1.0, 0.0]), "non-positive"),
        ],
    )
    def test_invalid_operator_mass_fails_before_a_step(self, mass, expected):
        strategy = _mass_strategy(SimpleNamespace(compute_lumped_mass=lambda: mass))
        with pytest.raises(RuntimeError, match=expected):
            strategy._compute_lumped_mass()


def _hyperelastic_card(*, rho: float | None) -> MaterialConfig:
    return MaterialConfig(
        id=0,
        regions=[1],
        type="HyperElastic",
        HyperElastic=NeoHookeanParams(model="neo_hookean", mu=80.0e9, kappa=170.0e9),
        Physical=None if rho is None else PhysicalParams(rho=rho),
    )


class TestPhysicalDensity:
    def test_infinite_density_rejected_by_schema_and_build_gate(self):
        with pytest.raises(ValueError, match="rho must be finite"):
            PhysicalParams(rho=math.inf)

        config = SimpleNamespace(
            physics=SimpleNamespace(mechanics=SimpleNamespace(analysis_type="explicit_dynamic")),
            materials=[SimpleNamespace(id=17, type="HyperElastic")],
        )
        assert _first_positive(math.inf) is None
        with pytest.raises(Exception, match=r"id=17.*rho=inf"):
            _assert_density_resolved_for_dynamics(config=config, rho_host=[math.inf])

    def test_uniformly_zero_mass_fails_despite_valid_density(self):
        strategy = _bare_strategy(
            sim=SimpleNamespace(Mass=_Field(np.zeros(8)), rho_by_mat=None),
            materials_cfg=[_hyperelastic_card(rho=STEEL_RHO)],
        )
        with pytest.raises(RuntimeError, match="uniformly zero") as excinfo:
            strategy._assert_lumped_mass_is_positive()
        assert "assembly" in str(excinfo.value).lower()

    def test_density_free_card_is_named_in_the_mass_error(self):
        strategy = _bare_strategy(
            sim=SimpleNamespace(Mass=_Field(np.zeros(8)), rho_by_mat=None),
            materials_cfg=[_hyperelastic_card(rho=None)],
        )
        with pytest.raises(RuntimeError) as excinfo:
            strategy._assert_lumped_mass_is_positive()
        msg = str(excinfo.value)
        assert "materials[0]" in msg and "id=0" in msg
        assert "Physical.rho=None" in msg

    def test_physical_rho_feeds_the_cfl_estimate_for_a_law_without_rho(self):
        law = SimpleNamespace(K=1.6667e11, mu=7.6923e10)
        strategy = _bare_strategy(
            sim=SimpleNamespace(),
            materials_cfg=[_hyperelastic_card(rho=STEEL_RHO)],
            constitutive={0: law},
        )
        expected = math.sqrt((law.K + 4.0 * law.mu / 3.0) / STEEL_RHO)
        assert strategy._estimate_material_wave_speed(law, physical_rho=STEEL_RHO) == pytest.approx(
            expected, rel=1e-12
        )

        strategy._sim = SimpleNamespace(h_min=0.001)
        dt = strategy._compute_cfl_dt()
        assert dt == pytest.approx(0.8 * 0.001 / expected, rel=1e-9)
        assert dt != pytest.approx(1e-6)

    def test_density_on_the_law_wins_over_the_card(self):
        law = SimpleNamespace(E=E_STEEL, nu=NU_STEEL, rho=STEEL_RHO)
        strategy = _bare_strategy(
            sim=SimpleNamespace(),
            materials_cfg=[_hyperelastic_card(rho=STEEL_RHO)],
            constitutive={0: law},
        )
        lam = E_STEEL * NU_STEEL / ((1.0 + NU_STEEL) * (1.0 - 2.0 * NU_STEEL))
        mu = E_STEEL / (2.0 * (1.0 + NU_STEEL))
        assert strategy._estimate_material_wave_speed(law, physical_rho=1.0) == pytest.approx(
            math.sqrt((lam + 2.0 * mu) / STEEL_RHO), rel=1e-12
        )

    def test_no_density_anywhere_resolves_none(self):
        law = SimpleNamespace(E=E_STEEL, nu=NU_STEEL)
        strategy = _bare_strategy(
            sim=SimpleNamespace(),
            materials_cfg=[_hyperelastic_card(rho=None)],
            constitutive={0: law},
        )
        assert strategy._estimate_material_wave_speed(law) is None


def test_damage_mass_scale_is_crack_energy_density():
    """The forward-Euler damage mass carries Gc/(c_alpha ell): PF_R is energy-scaled."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

    pf = SimpleNamespace(Params=SimpleNamespace(Gc=5000.0, c_alpha=np.pi, ell=5.0e-4))
    assert crack_energy_scale(pf) == pytest.approx(5000.0 / (np.pi * 5.0e-4), rel=1e-14)
    assert crack_energy_scale(None) == 1.0
    assert (
        crack_energy_scale(SimpleNamespace(Params=SimpleNamespace(Gc=0.0, c_alpha=1.0, ell=1.0)))
        == 1.0
    )


@pytest.mark.parametrize(("nverts", "factor"), [(8, 1.0), (4, 1.0), (20, 0.45), (10, 0.45)])
def test_mechanical_cfl_length_factor_per_element(nverts, factor):
    """dt_mech = cfl * f * h / c_p, f = 0.45 on HEX20 and TET10 (tools/element_cfl_scan.py)."""
    law = SimpleNamespace(E=E_STEEL, nu=NU_STEEL, rho=STEEL_RHO)
    strategy = _bare_strategy(
        sim=SimpleNamespace(h_min=0.001, nverts=nverts), constitutive={0: law}
    )
    c_p = strategy._estimate_material_wave_speed(law)
    assert strategy._compute_cfl_dt() == pytest.approx(0.8 * factor * 0.001 / c_p, rel=1e-12)


# ---------------------------------------------------------------------------
# Forward-Euler damage step: reaction limit from the per-GP reaction tangent
# ---------------------------------------------------------------------------
_AT_COEFFS = {"m": 2.0, "a1": 2.0, "a2": -0.5, "a3": 0.0}  # omega = (1 - d)^2


def _pf_params(*, xi, m=2.0, a1=2.0, a2=-0.5, a3=0.0, kappa=1e-6, Gc=2.0e3, ell=1.0e-3):
    from ticonstit.PFF.UniPF_Frac import compute_c_alpha

    return SimpleNamespace(
        Params=SimpleNamespace(
            Gc=Gc,
            ell=ell,
            c_alpha=compute_c_alpha(xi),
            xi=xi,
            m=m,
            a1=a1,
            a2=a2,
            a3=a3,
            kappa=kappa,
        )
    )


class TestReactionTangentFloor:
    """The drive-free part 2 (1 - xi) Gc / (c_alpha ell) of PF_R's reaction tangent."""

    def test_per_family(self):
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
            crack_energy_scale,
            reaction_tangent_floor,
        )

        at1, at2 = _pf_params(xi=1.0), _pf_params(xi=0.0)
        czm = _pf_params(xi=2.0, a1=60.0)
        assert reaction_tangent_floor(at1) == 0.0
        assert reaction_tangent_floor(at2) == pytest.approx(2.0 * crack_energy_scale(at2))
        assert reaction_tangent_floor(czm) == pytest.approx(-2.0 * crack_energy_scale(czm))
        assert reaction_tangent_floor(None) == 0.0


def _forward_euler_strategy(*, k2_max, pf, nverts=10, eta_t=1.0e-6, ell=1.0e-3):
    """A forward-Euler strategy wired for ``_setup_reaction_limit`` on test doubles.

    ``k2_max`` stands in for the device field ``_f_reaction_max`` that ``PF_R`` fills.
    """
    from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
        ExplicitForwardEulerPFFStrategy,
    )

    sim = _make_sim(h_min=2.5e-4)
    sim.nverts = nverts
    sim.Constit = SimpleNamespace(PF_Spall=pf, PF_ASB=None, has_spall=True, has_asb=False)
    integrator = SimpleNamespace(
        _f_reaction_max=np.array([k2_max]), _drive_spall=True, _drive_shear=True
    )
    config = _make_config(cfl_factor=0.8, eta_t=eta_t, ell=ell)
    strategy = ExplicitForwardEulerPFFStrategy.__new__(ExplicitForwardEulerPFFStrategy)
    strategy._config = config
    strategy._components = _make_components(sim)
    strategy._mech_op = strategy._components.fe_operators["mechanical"]
    strategy._sim = sim
    strategy._cfl_factor = 0.8
    strategy._pf_op = SimpleNamespace(integrator=integrator)
    strategy._pf_op_shear = None
    strategy._coupled_pf = False
    strategy._pf_viscosity = eta_t
    strategy._pf_viscosity_asb = 0.0
    strategy._step_count = 0
    strategy._dt_base = min(1.0e-5, strategy._compute_damage_cfl_dt())
    strategy._setup_reaction_limit()
    return strategy, integrator


def _closed_form_dt(dt_diff, k2, s, *, rho, eta_t=1.0e-6, cfl=0.8):
    lam = rho * k2 / (eta_t * s)
    return dt_diff / (1.0 + lam * dt_diff / (2.0 * cfl)), lam


class TestReactionLimitedDt:
    @pytest.mark.parametrize(
        "pf",
        [_pf_params(xi=1.0, **_AT_COEFFS), _pf_params(xi=2.0, a1=60.0)],
        ids=["at1", "wu_pfczm"],
    )
    def test_zero_drive_keeps_the_old_step(self, pf):
        # H = 0: AT1's K2 = 0 and PF-CZM's K2 = -2 s are clipped to 0 by PF_R's reduction.
        strategy, _ = _forward_euler_strategy(k2_max=0.0, pf=pf)
        assert strategy._reaction_drivers, "the spall driver must take part"
        assert strategy._reaction_limited_dt() == strategy._dt_base
        assert strategy._dt_base == strategy._compute_damage_cfl_dt()

    @pytest.mark.parametrize(("nverts", "rho"), [(8, 1.1), (20, 1.15), (4, 1.0), (10, 2.0)])
    def test_large_local_tangent_reduces_the_step_to_the_closed_form(self, nverts, rho):
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

        pf = _pf_params(xi=1.0, kappa=0.0, **_AT_COEFFS)
        s = crack_energy_scale(pf)
        k2 = 4000.0 * s
        strategy, _ = _forward_euler_strategy(k2_max=k2, pf=pf, nverts=nverts)
        dt_diff = strategy._compute_damage_cfl_dt()
        assert strategy._dt_base == dt_diff  # the damage limit governs this setup
        expected, lam = _closed_form_dt(dt_diff, k2, s, rho=rho)
        dt = strategy._reaction_limited_dt()
        assert dt == pytest.approx(expected, rel=1e-12)
        assert dt < 0.5 * dt_diff
        # The step sits exactly on the forward-Euler bound dt (lambda_diff + lambda_reac) = 2 cfl.
        assert dt * (2.0 * 0.8 / dt_diff + lam) == pytest.approx(2.0 * 0.8, rel=1e-12)

    def test_step_follows_the_reduced_tangent(self):
        strategy, integrator = _forward_euler_strategy(
            k2_max=0.0, pf=_pf_params(xi=1.0, **_AT_COEFFS)
        )
        (driver,) = strategy._reaction_drivers
        dt0 = strategy._reaction_limited_dt()
        # PF_R reduces into the device field; the sweep reads it once (_damage_substeps).
        integrator._f_reaction_max[0] = 1.0e12
        assert strategy._reaction_limited_dt() == dt0, "read once per step, after PF_R"
        driver.read_k2()
        dt_loaded = strategy._reaction_limited_dt()
        integrator._f_reaction_max[0] = 0.0
        driver.read_k2()
        assert dt_loaded < dt0
        assert strategy._reaction_limited_dt() == dt0

    def test_at2_is_reduced_at_zero_drive(self):
        """AT2's crack term alpha'' = 2 gives K2 = 2 s at H = 0, before any PF_R has run."""
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

        pf = _pf_params(xi=0.0, **_AT_COEFFS)
        s = crack_energy_scale(pf)
        strategy, _ = _forward_euler_strategy(k2_max=0.0, pf=pf)
        dt_diff = strategy._compute_damage_cfl_dt()
        expected, _ = _closed_form_dt(dt_diff, 2.0 * s, s, rho=2.0)
        dt = strategy._reaction_limited_dt()
        assert dt < strategy._dt_base
        assert dt == pytest.approx(expected, rel=1e-12)

    def test_rho_reac_constants_cover_the_scan(self):
        from tifem.Sim_managers.strategies.explicit_dynamic import _damage_reaction_rho

        # tools/element_cfl_scan.py worst rho_reac: HEX8 1.076, HEX20 1.114, TET4 1.0, TET10 1.985.
        for nverts, scanned in ((8, 1.076), (20, 1.114), (4, 1.0), (10, 1.985)):
            assert _damage_reaction_rho(nverts) >= scanned
        assert _damage_reaction_rho(27) == 2.0

    def test_deformed_mesh_leaves_the_reference_diffusion_limit_in_the_reaction_bound(self):
        """At h / h0 = 0.5 the combined bound keeps the reference diffusion limit.

        PF_R and the lumped damage mass are assembled on the reference mesh, so the TL refresh
        neither cuts the base step to the diffusion limit x (h / h0)^2 nor scales the driver's
        diffusion limit: the bound is the closed form at the unscaled ``dt_diff``.
        """
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

        pf = _pf_params(xi=1.0, kappa=0.0, **_AT_COEFFS)
        s = crack_energy_scale(pf)
        strategy, _ = _forward_euler_strategy(k2_max=40.0 * s, pf=pf, nverts=8)
        dt_diff = strategy._compute_damage_cfl_dt()
        strategy._cfl_h0 = 1.0
        strategy._cfl_dt_mech0 = 10.0 * dt_diff  # P-wave 5 dt_diff at h / h0 = 0.5: no cut
        strategy._cfl_dt_damage0 = dt_diff
        strategy._step_count = 10
        strategy._min_current_dilatational_length = lambda sim, displaced: 0.5
        strategy._refresh_deformed_cfl()
        assert strategy._dt_base == dt_diff
        assert strategy._cfl_last.dt_diffusion == dt_diff
        expected, _ = _closed_form_dt(dt_diff, 40.0 * s, s, rho=1.1)
        assert strategy._reaction_limited_dt() == pytest.approx(expected, rel=1e-12)
        assert strategy._dt_base == dt_diff  # never written by the reaction limit

    def test_reaction_bound_below_the_floor_stops_the_run(self):
        """A reaction tangent that drives the bound below min_dt_ratio x dt0 raises, naming the driver."""
        from tifem.Sim_managers.strategies.base import ExplicitDtCollapse
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

        pf = _pf_params(xi=1.0, kappa=0.0, **_AT_COEFFS)
        s = crack_energy_scale(pf)
        strategy, _integrator = _forward_euler_strategy(k2_max=0.0, pf=pf, nverts=8)
        strategy._time = 0.0
        strategy._start_dt_floor()  # floor min_dt_ratio x dt0
        strategy._reaction_limited_dt()
        (driver,) = strategy._reaction_drivers
        driver.k2[0] = 1.0e10 * s  # lambda dt_diff / (2 cfl) ~ 1e8: bound ~ 1e-8 dt0, below
        with pytest.raises(ExplicitDtCollapse, match=r"bound of the Phi driver.*K2 = ") as err:
            strategy._reaction_limited_dt()
        assert f"(governing bound: Phi reaction (K2 = {1.0e10 * s:.3e}))" in str(err.value)


class TestDtBoundsDiagnostic:
    """The progress companion line names the governing bound from host scalars only."""

    def _strategy(self, k2_factor):
        from tifem.Sim_managers.strategies.explicit_dynamic import DeformedCflLimits
        from tifem.Sim_managers.strategies.explicit_forward_euler_pff import crack_energy_scale

        pf = _pf_params(xi=1.0, kappa=0.0, **_AT_COEFFS)
        s = crack_energy_scale(pf)
        strategy, _ = _forward_euler_strategy(k2_max=k2_factor * s, pf=pf, nverts=8)
        dt_diff = strategy._compute_damage_cfl_dt()
        strategy._cfl_dt_mech0 = 4.0 * dt_diff
        strategy._cfl_dt_damage0 = dt_diff
        strategy._cfl_h0 = 1.0
        strategy._cfl_last = DeformedCflLimits(0.5, 2.0 * dt_diff, dt_diff, dt_diff)
        strategy._time = 1.0e-6
        return strategy, dt_diff

    def _line(self, strategy, dt, monkeypatch, caplog):
        from taichi.lang.field import Field

        def no_read_back(self, *args, **kwargs):
            raise AssertionError(f"{self} read back to the host in the progress diagnostics")

        class NoDeviceRead:
            def __getitem__(self, index):
                raise AssertionError("the progress diagnostics read the reaction maximum")

        (driver,) = strategy._reaction_drivers
        object.__setattr__(driver, "reaction_max", NoDeviceRead())
        monkeypatch.setattr(Field, "to_numpy", no_read_back)
        monkeypatch.setattr(Field, "__getitem__", no_read_back)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            strategy._log_progress(42, dt, 3.0e-6, 61.0, 0.0, (1.0, 40))
        lines = [r.getMessage() for r in caplog.records]
        assert lines[0].startswith("step 42: t = ")
        return lines[1]

    def test_diffusion_bound_line(self, monkeypatch, caplog):
        strategy, dt_diff = self._strategy(0.0)
        dt = strategy._reaction_limited_dt()
        assert dt == dt_diff
        line = self._line(strategy, dt, monkeypatch, caplog)
        assert line == (
            f"step 42 dt bounds: P-wave {2.0 * dt_diff:.4e} s (h/h0 0.5000); Phi: reference "
            f"diffusion {dt_diff:.4e} s, reaction-limited {dt_diff:.4e} s, K2 {0.0:.4e}; "
            f"dt {dt_diff:.4e} s set by reference spall diffusion; Courant number 0.400 on the "
            "smallest element at the last deformed-mesh check (limit 1; dt rescaled to cfl_factor "
            "0.8 when above 0.9 at a check every 10 steps)"
        )

    def test_courant_number_states_the_step_against_the_bare_stability_length(
        self, monkeypatch, caplog
    ):
        # The printed P-wave bound carries cfl_factor (0.8): a step 1.125x above it sits at
        # Courant 0.9, the rescale trigger, not above the stability limit.
        strategy, dt_diff = self._strategy(0.0)
        strategy._reaction_limited_dt()
        line = self._line(strategy, 2.25 * dt_diff, monkeypatch, caplog)
        assert "Courant number 0.900 on the smallest element" in line
        assert "(limit 1; dt rescaled to cfl_factor 0.8 when above 0.9" in line

    def test_reaction_bound_line(self, monkeypatch, caplog):
        strategy, dt_diff = self._strategy(40.0)
        dt = strategy._reaction_limited_dt()
        assert dt < dt_diff
        (driver,) = strategy._reaction_drivers
        k2 = driver.k2[0]
        line = self._line(strategy, dt, monkeypatch, caplog)
        assert f"reaction-limited {dt:.4e} s, K2 {k2:.4e}" in line
        assert f"dt {dt:.4e} s set by Phi reaction; Courant number " in line
        # A step clipped below every bound (ramp start, end time) says so.
        line = self._line(strategy, 0.5 * dt, monkeypatch, caplog)
        assert "set by Phi reaction, clipped to an event; Courant number " in line


class TestSameStepCheck:
    """The sweep is split when its own step's tangent exceeds the bound the step was sized with."""

    def _strategy(self):
        from tifem.Sim_managers.strategies._pf_helper import SPALL

        strategy, integrator = _forward_euler_strategy(
            k2_max=0.0, pf=_pf_params(xi=1.0, **_AT_COEFFS), nverts=8
        )
        strategy._dt = strategy._reaction_limited_dt()
        return strategy, integrator, SPALL

    def test_no_split_while_the_step_is_stable(self):
        strategy, _integrator, spall = self._strategy()
        (driver,) = strategy._reaction_drivers
        # r = cfl (0.8) at K2 = 0: stable, one sweep.
        assert strategy._stability_number(driver, strategy._dt, 0.0) == pytest.approx(0.8)
        assert strategy._damage_substeps(spall) == 1

    def test_jump_splits_the_sweep_back_onto_the_bound(self):
        strategy, integrator, spall = self._strategy()
        (driver,) = strategy._reaction_drivers
        lam_diff = 2.0 * 0.8 / driver.dt_diff
        # A tangent that makes r = 2.0 needs ceil(2.0 / 0.8) = 3 sub-sweeps.
        k2 = (2.0 * 2.0 / strategy._dt - lam_diff) / driver.scale
        integrator._f_reaction_max[0] = k2
        n = strategy._damage_substeps(spall)
        assert n == 3
        assert strategy._stability_number(driver, strategy._dt / n, k2) <= 0.8 + 1e-12
        assert driver.last_k2() == pytest.approx(k2)  # the next step is sized with it
        assert strategy._reaction_limited_dt() < strategy._dt

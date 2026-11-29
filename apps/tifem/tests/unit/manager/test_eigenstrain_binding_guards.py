"""The eigenstrain binding in the operator factory fails closed when it cannot bind.

Each guard sits where a configured eigenstrain could otherwise be dropped without a word: an
integrator without ``bind_eigenstrain``, groups whose parameter rows name no configured card,
a grouped integrator family that does not apply eigenstrains, and execution groups that do not
map one to one onto the material groups.
"""

from types import SimpleNamespace

import pytest

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories import operator_factory as of


def _config(eigenstrains=("thermal",)):
    physics = {
        "mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"},
        "thermal": {"enabled": True, "coupling": "staggered"},
    }
    if eigenstrains:
        physics["mechanics"]["eigenstrains"] = list(eigenstrains)
    thermal = {"thermal_expansion": 1.2e-5, "specific_heat": 460.0, "conductivity": 45.0}
    if eigenstrains:
        thermal["stress_free_temperature"] = 300.0
    return SimConfig(
        name="eig",
        mesh={"file": "bar.inp", "element_type": "hex8"},
        physics=physics,
        materials=[
            {
                "id": mid,
                "regions": [mid],
                "type": "Elastic",
                "Elastic": {"E": 2e11, "nu": 0.3, "rho": 7800.0},
                "Thermal": dict(thermal),
            }
            for mid in (3, 5)
        ],
        boundary_conditions={"dirichlet": []},
        solver={
            "time": {"total": 1.0, "dt": 1.0},
            "mechanical": {"type": "newton_krylov"},
            "thermal": {"type": "implicit"},
        },
    )


def _group(*ids):
    return SimpleNamespace(param_rows=tuple({"id": i} for i in ids))


def test_integrator_without_bind_eigenstrain_raises():
    config = _config()
    with pytest.raises(NotImplementedError, match="has no bind_eigenstrain"):
        of._bind_route_eigenstrains(config, SimpleNamespace(), object(), list(config.materials))


def test_integrator_without_bind_eigenstrain_is_fine_without_eigenstrains():
    config = _config(eigenstrains=())
    of._bind_route_eigenstrains(config, SimpleNamespace(), object(), list(config.materials))


def test_route_cards_resolve_the_owners():
    config = _config()
    assert [c.id for c in of._route_cards(config, (_group(5),))] == [5]
    # A single integrator over the whole mesh serves every card.
    assert [c.id for c in of._route_cards(config, ())] == [3, 5]


@pytest.mark.parametrize("group", [_group(), _group(99), _group(3, 99)])
def test_route_cards_refuse_unresolved_groups(group):
    with pytest.raises(RuntimeError, match="cannot resolve the material cards"):
        of._route_cards(_config(), (group,))


def test_grouped_family_without_eigenstrains_refuses():
    with pytest.raises(NotImplementedError, match="grouped classical_gtn integrators"):
        of._grouped_eigenstrain_cards(
            _config(), of.GroupedKind.CLASSICAL_GTN, (_group(3), _group(5)), 2
        )


def test_grouped_execution_mismatch_refuses():
    with pytest.raises(RuntimeError, match="one execution group per material group"):
        of._grouped_eigenstrain_cards(
            _config(), of.GroupedKind.CONSTANT_ELASTIC, (_group(3), _group(5)), 1
        )


def test_grouped_cards_per_group():
    cards = of._grouped_eigenstrain_cards(
        _config(), of.GroupedKind.RATE_FORM, (_group(5), _group(3)), 2
    )
    assert [[c.id for c in row] for row in cards] == [[5], [3]]
    assert of._grouped_eigenstrain_cards(None, of.GroupedKind.RATE_FORM, (), 0) is None
    assert (
        of._grouped_eigenstrain_cards(
            _config(eigenstrains=()), of.GroupedKind.CLASSICAL_GTN, (_group(3),), 1
        )
        is None
    )


@pytest.mark.parametrize("flag", ["_compose_eos", "_eos_stress"])
def test_integrator_that_evaluates_the_eos_refuses_an_eigenstrain(flag):
    """A route whose pressure comes from the EOS would count the thermal volume twice."""
    import taichi as ti

    from ticonstit.eig_strain import EigenstrainCoupling, ThermalExpansion
    from tifem.FE_integrators._eigenstrain import EigenstrainKinematicsMixin

    class _Integrator(EigenstrainKinematicsMixin):
        float_ti = ti.f64

        def __init__(self):
            self.Sim = SimpleNamespace(Temperature=object())
            setattr(self, flag, True)
            self._eig_init()

    coupling = EigenstrainCoupling.from_contributions([ThermalExpansion.isotropic(1e-5, 300.0)])
    with pytest.raises(NotImplementedError, match="equation of state"):
        _Integrator().bind_eigenstrain(coupling)

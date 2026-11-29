"""SimDataBridge state gates, driven unbound on stubs (no Taichi program).

The frozen-history capability gate consulted by ``mech_step(refresh_history=False)``,
and the candidate-checkpoint inventory of coupled-state shadows.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tifft.domains.material_domain_manager import PHYS_PFF, PHYS_PLASTIC
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge


class _Bridge:
    """The narrow slice of ``SimDataBridge`` the capability walk reads."""

    can_reequilibrate_with_frozen_history = SimDataBridge.can_reequilibrate_with_frozen_history
    _frozen_history_domain_reasons = SimDataBridge._frozen_history_domain_reasons
    _FROZEN_HISTORY_MECHANICAL_MODES = SimDataBridge._FROZEN_HISTORY_MECHANICAL_MODES
    mech_step = SimDataBridge.mech_step
    refresh_converged_small_strain_state = SimDataBridge.refresh_converged_small_strain_state

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Obj:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _elastic_domain(mat_id=1):
    return _Obj(mat_id=mat_id, phys_flags=PHYS_PFF, constitutive_kind="standard")


def _pair_domain(mat_id=2):
    """A Chen21 pair boxel: PFF-flagged, local CZM with a nonlinear residual."""
    return _Obj(
        mat_id=mat_id,
        phys_flags=PHYS_PFF,
        constitutive_kind="composite_pair",
        local_czm=_Obj(residual_mode="nonlinear"),
    )


def make_bridge(
    *,
    domains=None,
    mode="newton",
    formulation="small_strain",
    transaction=True,
    sim_data=None,
    configs=None,
    materials=None,
):
    if domains is None:
        domains = [_elastic_domain(), _pair_domain()]
    if configs is None:
        configs = [_Obj(id=1, type="Elastic"), _Obj(id=2, type="Elastic")]
    if materials is None:
        law = _Obj(requires_history=False)
        model = _Obj(StressModel=_Obj(elastic=law), requires_history=False)
        materials = dict.fromkeys((1, 2), model)
    if sim_data is None:
        sim_data = _Obj(has_plastic_small_strain=False, has_plastic_finite_strain=False, ndim=3)
    return _Bridge(
        _formulation=formulation,
        _load_step_transaction_snapshot=object() if transaction else None,
        _sim_manager=_Obj(mechanical_mode=mode, step=lambda *a, **kw: True),
        _sim_data=sim_data,
        _dm=_Obj(domains=list(domains)),
        _material_configs=list(configs),
        _materials=dict(materials),
        _mech_generation=0,
    )


class TestThePermittedConfiguration:
    def test_newton_with_a_nonlinear_local_czm_is_permitted(self):
        """A strain-dependent interface response is not a history while a transaction is open."""
        cap = make_bridge(mode="newton").can_reequilibrate_with_frozen_history()
        assert cap["permitted"], cap["reasons"]
        assert cap["reasons"] == ()
        assert cap["mechanical_mode"] == "newton"
        assert cap["active_load_step_transaction"] is True

    def test_linear_is_still_permitted(self):
        cap = make_bridge(mode="linear").can_reequilibrate_with_frozen_history()
        assert cap["permitted"], cap["reasons"]

    def test_a_composite_with_no_frozen_c_eff_is_still_permitted(self):
        """A missing linear ``C_eff`` makes the tangent strain-dependent, not the history live."""
        domain = _Obj(
            mat_id=2,
            phys_flags=PHYS_PFF,
            constitutive_kind="composite_multiphase",
            local_czm=None,
            composite_data=_Obj(C_eff_p2=None),
            mechanical_split="full_miehe",
        )
        cap = make_bridge(
            domains=[_elastic_domain(), domain]
        ).can_reequilibrate_with_frozen_history()
        assert cap["permitted"], cap["reasons"]

    def test_mech_step_admits_the_permitted_configuration(self):
        """``mech_step`` consults the gate and then enters the solve."""
        calls = []
        bridge = make_bridge(mode="newton")
        bridge._sim_manager.step = lambda *a, **kw: calls.append(kw) or True
        bridge._mechanical_diagnostics = lambda arr: {"converged": True}
        bridge.snapshot_stress_all_domains = lambda: None
        bridge._damage_enabled = False
        SimDataBridge.mech_step(
            bridge, 0, np.zeros((3, 3)), 1.0, reequilibrate=True, refresh_history=False
        )
        assert len(calls) == 1


class TestTheRefusedConfigurations:
    def test_bulk_plasticity_is_refused(self):
        plastic = _Obj(mat_id=1, phys_flags=PHYS_PFF | PHYS_PLASTIC, constitutive_kind="standard")
        cap = make_bridge(domains=[plastic, _pair_domain()]).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("PHYS_PLASTIC" in r for r in cap["reasons"])

    def test_an_allocated_plastic_carrier_is_refused_even_with_no_plastic_domain(self):
        """Fails closed on the allocation, not only on the domain flag."""
        sd = _Obj(has_plastic_small_strain=True, has_plastic_finite_strain=False, ndim=3)
        cap = make_bridge(sim_data=sd).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("has_plastic_small_strain" in r for r in cap["reasons"])

    def test_finite_strain_is_refused(self):
        cap = make_bridge(formulation="finite_strain").can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("small_strain" in r for r in cap["reasons"])

    def test_no_transaction_is_refused(self):
        cap = make_bridge(transaction=False).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("transaction" in r for r in cap["reasons"])

    def test_an_unknown_mechanical_mode_is_refused(self):
        cap = make_bridge(mode="arc_length").can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("arc_length" in r for r in cap["reasons"])

    def test_an_unknown_constitutive_kind_is_refused(self):
        odd = _Obj(mat_id=3, phys_flags=0, constitutive_kind="surface_lattice")
        cap = make_bridge(domains=[_elastic_domain(), odd]).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("surface_lattice" in r for r in cap["reasons"])

    def test_a_non_elastic_standard_material_is_refused(self):
        cap = make_bridge(
            configs=[_Obj(id=1, type="viscoplastic"), _Obj(id=2, type="Elastic")]
        ).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("not stateless Elastic" in r for r in cap["reasons"])

    def test_a_material_reporting_constitutive_history_is_refused(self):
        law = _Obj(requires_history=True)
        model = _Obj(StressModel=_Obj(elastic=law), requires_history=False)
        cap = make_bridge(materials={1: model, 2: model}).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("constitutive history" in r for r in cap["reasons"])

    def test_a_half_built_bridge_is_refused(self):
        bridge = _Bridge(_formulation="small_strain")
        cap = bridge.can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("SimManager is not constructed" in r for r in cap["reasons"])
        assert any("MaterialDomainManager" in r for r in cap["reasons"])

    def test_an_unclassifiable_domain_is_refused_rather_than_crashing(self):
        """An exception anywhere in the walk is a refusal, never a traceback or a permit."""
        cap = make_bridge(
            domains=[_elastic_domain(), object()]
        ).can_reequilibrate_with_frozen_history()
        assert not cap["permitted"]
        assert any("capability walk raised" in r for r in cap["reasons"])

    def test_the_reasons_are_all_reported_not_just_the_first(self):
        cap = make_bridge(
            formulation="finite_strain", transaction=False, mode="arc_length"
        ).can_reequilibrate_with_frozen_history()
        assert len(cap["reasons"]) >= 3


class TestMechStepConsultsTheGate:
    @pytest.mark.parametrize(
        "kwargs,needle",
        [
            ({"formulation": "finite_strain"}, "small_strain"),
            ({"transaction": False}, "transaction"),
            ({"mode": "arc_length"}, "arc_length"),
        ],
    )
    def test_a_refused_configuration_raises_before_any_mechanics(self, kwargs, needle):
        calls = []
        bridge = make_bridge(**kwargs)
        bridge._sim_manager.step = lambda *a, **kw: calls.append(1)
        with pytest.raises(ValueError, match="Frozen-history mechanics refused") as exc:
            SimDataBridge.mech_step(
                bridge, 0, np.zeros((3, 3)), 1.0, reequilibrate=True, refresh_history=False
            )
        assert needle in str(exc.value)
        assert calls == []

    def test_reequilibrate_false_is_refused_even_on_a_capable_bridge(self):
        """A frozen-history call is a fixed-load re-solve, never a load increment."""
        calls = []
        bridge = make_bridge()
        bridge._sim_manager.step = lambda *a, **kw: calls.append(1)
        with pytest.raises(ValueError, match="reequilibrate=False"):
            SimDataBridge.mech_step(
                bridge, 0, np.zeros((3, 3)), 1.0, reequilibrate=False, refresh_history=False
            )
        assert calls == []

    def test_the_default_path_never_consults_the_gate(self):
        """``refresh_history=True`` never consults the gate."""
        bridge = make_bridge(formulation="finite_strain", transaction=False, mode="arc_length")

        def _boom():
            raise AssertionError("the capability gate ran on the default path")

        bridge.can_reequilibrate_with_frozen_history = _boom
        bridge._sim_manager.step = lambda *a, **kw: False
        bridge._mechanical_diagnostics = lambda arr: {"converged": False}
        bridge._sync_F_from_sim_data = lambda: None
        out = SimDataBridge.mech_step(bridge, 0, np.zeros((3, 3)), 1.0)
        assert out == {"converged": False}


class TestCandidateShadowInventory:
    """``_candidate_state_fields`` unpacks the full seven-wide coupled-shadow tuple.

    see lesson L276
    """

    @staticmethod
    def inventory(shadows, out=None):
        stub = SimpleNamespace(
            _load_step_state_fields=lambda: [],
            _CANDIDATE_EXCLUDED_FIELD_NAMES=frozenset(),
            _coupled_shadows=shadows,
            _coupled_out=out,
        )
        return [name for name, _field in SimDataBridge._candidate_state_fields(stub)]

    def test_every_shadow_of_a_seven_wide_record_is_inventoried(self):
        contact, a1, gc_scale, axial, branch = (object() for _ in range(5))
        shadows = [("yarn", object(), contact, a1, gc_scale, axial, branch)]
        assert self.inventory(shadows) == [
            "shadow.yarn.contact",
            "shadow.yarn.a1",
            "shadow.yarn.gc_scale",
            "shadow.yarn.axial",
        ]

    def test_a_record_without_an_axial_branch_contributes_three(self):
        contact, a1, gc_scale = (object() for _ in range(3))
        shadows = [("matrix", object(), contact, a1, gc_scale, None, None)]
        assert self.inventory(shadows) == [
            "shadow.matrix.contact",
            "shadow.matrix.a1",
            "shadow.matrix.gc_scale",
        ]

    def test_a_shared_field_is_inventoried_once(self):
        shared = object()
        shadows = [
            ("yarn", object(), shared, shared, shared, None, None),
            ("tow", object(), shared, object(), object(), None, None),
        ]
        names = self.inventory(shadows)
        assert names.count("shadow.yarn.contact") == 1
        assert "shadow.yarn.a1" not in names
        assert "shadow.tow.a1" in names

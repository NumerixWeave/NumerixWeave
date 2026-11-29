"""``updated_lagrangian`` is refused fail-loud at every entry point that sees the formulation.

ElementFactory (via the missing ``Element_class_UL``), ComponentFactory (re-wrapped as
RuntimeError), FEOperatorFactory, the grouped builder and the plastic integrator setter.
"""

from __future__ import annotations

import pytest
import taichi as ti


# --------------------------------------------------------------------------- #
# Runtime helpers
# --------------------------------------------------------------------------- #
class _LightSim:
    """Smallest object ``MechanicalIntegrator.__init__`` accepts.

    ``NELM = 0`` skips the full-mesh ``_tl_Cmat`` / ``_tl_Spk2`` allocation, so
    construction costs one scalar SNode and no kernel JIT.  Everything under test
    here is host-side dispatch and host-side validation.
    """

    dim = 3
    NELM = 0
    nverts = 8
    default_fp = ti.f64
    element = None

    def __init__(self):
        self.debug = type("_dbg", (), {"assemble_full_K": False})()
        self.GlobalDiag = _Recorder("GlobalDiag.fill")


class _Recorder:
    """Callable that records its invocations (and answers ``.fill``)."""

    def __init__(self, name: str):
        self.name = name
        self.calls: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)

    @property
    def fill(self):
        return self


def _make_recorded_integrator(integrator_cls, formulation: str, *, run_init: bool):
    """A REAL ``integrator_cls`` instance with recorder kernels, set to *formulation*.

    ``run_init=True`` runs the real ``__init__`` against :class:`_LightSim`
    (``NELM = 0``, so no full-mesh field is allocated).  ``run_init=False`` uses
    ``cls.__new__(cls)`` for the classes whose ``__init__`` needs a live ``Sim``
    (element tables, ``Constit``, PF models) that host-side dispatch never reads.

    Either way the object **is an instance of the real class**, so
    ``instance._formulation = value`` travels the real assignment path and any
    data descriptor on the MRO intercepts it.  A duck-typed stand-in has its own
    type, so the integrator's own guard would be bypassed.

    The three ``@ti.kernel`` attributes are plain functions on the class (NOT data
    descriptors — asserted below), so per-instance recorders shadow them and no
    kernel is ever JIT-compiled.
    """
    trace: list[str] = []

    def _recorder(name):
        def _call(*args):
            trace.append(f"{name}{args}")

        return _call

    if run_init:
        integ = integrator_cls(_LightSim())
    else:
        integ = integrator_cls.__new__(integrator_cls)
        integ.Sim = _LightSim()
        integ._grouped = False
    integ._formulation = formulation
    for name in (
        "_tl_store_cmat_kernel",
        "_tl_contract_kernel",
        "_calc_element_stiffness_kernel",
    ):
        owner = next((k for k in integrator_cls.__mro__ if name in k.__dict__), None)
        if owner is not None:
            assert not hasattr(type(owner.__dict__[name]), "__set__"), (
                f"{name} became a data descriptor; per-instance recorders no longer "
                "shadow it and this trace would JIT the real kernel"
            )
        setattr(integ, name, _recorder(name))
    return integ, trace


def _stiffness_dispatch_trace(integrator_cls, formulation: str, *, run_init: bool = True):
    """Kernels the REAL ``Calc_Element_Stiffness`` selects for *formulation*.

    Runs on a real instance of *integrator_cls* (see
    :func:`_make_recorded_integrator`), so the ``_formulation`` assignment is
    subject to whatever guard the class actually has.
    """
    integ, trace = _make_recorded_integrator(integrator_cls, formulation, run_init=run_init)
    integ.Calc_Element_Stiffness()
    return trace


def _ul_physics_config():
    """A minimal ``SimConfig`` whose only unusual property is the UL formulation."""
    from tifem.Sim_managers.config.schema import (
        BCConfig,
        ElasticParams,
        MaterialConfig,
        MechanicsConfig,
        PhysicsConfig,
        SimConfig,
        SolverConfig,
        TimeConfig,
    )

    return SimConfig(
        name="ul_probe",
        mesh={"file": "does_not_exist.inp", "element_type": "hex8"},
        physics=PhysicsConfig(mechanics=MechanicsConfig(formulation="updated_lagrangian")),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
    )


class TestUpdatedLagrangianFormulation:
    """updated_lagrangian is refused at every supported entry point; no silent small-strain fall-through."""

    def test_plastic_integrator_stiffness_dispatch_selects_tl_and_small_strain_kernels(self):
        """The host-side ``Calc_Element_Stiffness`` dispatch selects the TL kernels for total_lagrangian and the small-strain kernel for small_strain, and the two remain distinguishable."""
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

        tl = _stiffness_dispatch_trace(MechanicalIntegrator, "total_lagrangian")
        ss = _stiffness_dispatch_trace(MechanicalIntegrator, "small_strain")
        assert tl == ["_tl_store_cmat_kernel()", "_tl_contract_kernel()"], tl
        assert ss == ["_calc_element_stiffness_kernel(True,)"], ss
        assert tl != ss, "TL and small_strain must remain distinguishable"

    def test_updated_lagrangian_refused_by_element_and_operator_factories(self):
        """ElementFactory refuses updated_lagrangian through the failed ``Element_class_UL`` import, not through the generic unsupported-formulation guard."""
        from tifem.Sim_managers.config.schema import MechanicsConfig, PhysicsConfig
        from tifem.Sim_managers.factories.element_factory import (
            _SUPPORTED_FORMULATIONS,
            ElementFactory,
        )

        mesh_cfg = type("_M", (), {"element_type": "hex8", "integration": "reduced"})()
        physics = PhysicsConfig(mechanics=MechanicsConfig(formulation="updated_lagrangian"))

        with pytest.raises(NotImplementedError, match="Updated Lagrangian"):
            ElementFactory.create(mesh_cfg, physics, ti_type=ti.f64)

        # The generic unsupported-formulation guard cannot be what fired, because
        # _SUPPORTED_FORMULATIONS lists updated_lagrangian. The real gate is the
        # failed import of Element_class_UL. If someone ever "tidied" the set by
        # removing the entry, this test would still pass on the generic guard and
        # silently stop covering the import branch — so pin both facts.
        assert "updated_lagrangian" in _SUPPORTED_FORMULATIONS, (
            "the UL refusal must come from the failed Element_class_UL import, not "
            "from the generic unsupported-formulation guard"
        )
        with pytest.raises(NotImplementedError) as exc:
            ElementFactory.create(mesh_cfg, physics, ti_type=ti.f64)
        assert isinstance(exc.value.__cause__, ImportError), (
            "ElementFactory must raise FROM the Element_class_UL ImportError "
            f"(got __cause__={exc.value.__cause__!r})"
        )
        assert "Element_class_UL" in str(exc.value)

        # And the module genuinely does not exist.
        with pytest.raises(ImportError):
            import tifem.Elements.Element_class_UL  # noqa: F401 (intentional)

        # No silent fall-through: a supported construction path never reaches a
        # small-strain assembly under a UL config.
        from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory

        with pytest.raises(NotImplementedError, match="updated_lagrangian"):
            FEOperatorFactory.create(_ul_physics_config(), object())


class TestUpdatedLagrangianGuards:
    """Each entry point raises before any allocation or kernel compile."""

    def test_plastic_integrator_refuses_updated_lagrangian_formulation(self):
        """The plastic integrator refuses an updated_lagrangian assignment, PRE-JIT, fail-loud."""
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            FiniteStrainMechanicalIntegrator,
            MechanicalIntegrator,
        )

        for cls in (MechanicalIntegrator, FiniteStrainMechanicalIntegrator):
            integ = cls(_LightSim())
            assert integ._formulation == "small_strain"
            # The two live formulations still round-trip unchanged.
            for good in ("total_lagrangian", "small_strain"):
                integ._formulation = good
                assert integ._formulation == good
            with pytest.raises(NotImplementedError, match="updated_lagrangian"):
                integ._formulation = "updated_lagrangian"
            # And the refusal leaves the instance in its previous, valid state.
            assert integ._formulation == "small_strain"

    def test_component_factory_rewraps_ul_refusal_as_runtime_error(self):
        """The surfaced exception TYPE differs by entry point — both fail loud."""
        from tifem.Sim_managers.factories.component_factory import ComponentFactory

        cfg = _ul_physics_config()
        with pytest.raises(RuntimeError) as exc:
            ComponentFactory.build(cfg, object())
        # RuntimeError, NOT NotImplementedError (the two are unrelated types).
        assert not isinstance(exc.value, NotImplementedError)
        assert "ElementFactory failed" in str(exc.value)
        assert "Updated Lagrangian" in str(exc.value)
        assert isinstance(exc.value.__cause__, NotImplementedError)

        # Control, so this cannot pass for the wrong reason: the SAME config with a
        # supported formulation gets PAST element construction and dies later, on
        # the deliberately-missing mesh file. That proves the UL failure really was
        # attributed to the element step and not to anything incidental.
        cfg.physics.mechanics.formulation = "total_lagrangian"
        with pytest.raises(RuntimeError) as exc2:
            ComponentFactory.build(cfg, object())
        assert "ElementFactory failed" not in str(exc2.value)

    def test_grouped_operator_builder_refuses_ul(self):
        """``build_grouped_mechanical_operator`` refuses UL before allocating."""
        from tifem.Sim_managers.factories.operator_factory import (
            build_grouped_mechanical_operator,
        )

        with pytest.raises(NotImplementedError, match="updated_lagrangian"):
            build_grouped_mechanical_operator(
                object(), [object()], formulation="updated_lagrangian"
            )

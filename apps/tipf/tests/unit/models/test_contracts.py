"""Runtime-checkable model protocols are structural, and the models honour ``boundary_state_fields``.

``IsotropicAnisotropy`` is the identity ``AnisotropyKernel`` on ``kappa_iso``.
"""

import importlib

import pytest

from tipf.Models.contracts import (
    AnisotropyKernel,
    BinaryNonConservedPF,
    ConcentrationCouplingMixin,
    ConservedPFModel,
    ExplicitFDStepModel,
    IsotropicAnisotropy,
    MechanicalDrivingForce,
    MultiphaseNonConservedPF,
    NonConservedPFModel,
    PFModelBase,
)


class TinyPFModel:
    dtype = float
    n_phases = 3

    def __init__(self):
        self.phis = object()

    def free_energy(self, phis, c_i, T):
        return 0.0

    def gibbs_simplex_project(self, phis, M):
        return phis

    def boundary_state_fields(self):
        return {"phis": self.phis}


class TinyNonConservedModel(TinyPFModel):
    def functional_derivative_F_phi(self, phis, lap_i, phase_idx):
        return 0.0


class TinyConservedModel(TinyPFModel):
    def chemical_potential(self, phis, c_i, T):
        return 0.0


class TinyMultiphaseNonConservedModel(TinyNonConservedModel):
    def driving_force(self, phis, c_i, T):
        return 0.0


class TinyBinaryNonConservedModel(TinyNonConservedModel):
    """The binary protocol is an arity marker with no extra methods."""


class TinyConcentrationCoupling:
    def partition_concentrations(self, phis, c, T):
        return c

    def equilibrium_concentration(self, T):
        return 0.0

    def mobility_correction(self, T, c_i, c_eq):
        return 0.0

    def antitrapping(self, phis, c_i, phis_rates, grad_phi_i):
        return 0.0


class TinyAnisotropyKernel:
    def kappa(self, grad_phi_i, kappa_iso):
        return kappa_iso * 1.1


class TinyMechanicalDrivingForce:
    version = "mechanical-driving-force-v1"
    description = "tiny structural test provider"

    def delta_f(self, phase_a: int, phase_b: int):
        return 0.0


class TestModelContracts:
    def test_structural_conformance_toy_classes_satisfy_protocols(self):
        assert isinstance(TinyPFModel(), PFModelBase)
        assert isinstance(TinyNonConservedModel(), NonConservedPFModel)
        assert isinstance(TinyConservedModel(), ConservedPFModel)
        assert isinstance(TinyMultiphaseNonConservedModel(), MultiphaseNonConservedPF)
        assert isinstance(TinyBinaryNonConservedModel(), BinaryNonConservedPF)
        assert isinstance(TinyConcentrationCoupling(), ConcentrationCouplingMixin)
        assert isinstance(TinyAnisotropyKernel(), AnisotropyKernel)
        assert isinstance(TinyMechanicalDrivingForce(), MechanicalDrivingForce)

        # Conforming to the richer protocol implies conforming to its parents.
        multi = TinyMultiphaseNonConservedModel()
        assert isinstance(multi, NonConservedPFModel)
        assert isinstance(multi, PFModelBase)

    def test_negative_check_missing_method_fails_isinstance(self):
        class IncompletePFModel:
            dtype = float
            n_phases = 3

            def __init__(self):
                self.phis = object()

            def free_energy(self, phis, c_i, T):
                return 0.0

            def boundary_state_fields(self):
                return {"phis": self.phis}

        class MissingAttrPFModel:
            dtype = float

            def __init__(self):
                self.phis = object()

            def free_energy(self, phis, c_i, T):
                return 0.0

            def gibbs_simplex_project(self, phis, M):
                return phis

            def boundary_state_fields(self):
                return {"phis": self.phis}

        class IncompleteConcentrationCoupling:
            def partition_concentrations(self, phis, c, T):
                return c

            def equilibrium_concentration(self, T):
                return 0.0

            def mobility_correction(self, T, c_i, c_eq):
                return 0.0

        class IncompleteAnisotropyKernel:
            pass

        assert not isinstance(IncompletePFModel(), PFModelBase)
        assert not isinstance(MissingAttrPFModel(), PFModelBase)
        assert not isinstance(IncompleteConcentrationCoupling(), ConcentrationCouplingMixin)
        assert not isinstance(IncompleteAnisotropyKernel(), AnisotropyKernel)
        # Missing driving_force fails the stricter multiphase protocol.
        assert not isinstance(TinyNonConservedModel(), MultiphaseNonConservedPF)

    def test_anisotropy_kernel_isotropic_anisotropy_default(self):
        default_kernel = IsotropicAnisotropy()

        assert isinstance(default_kernel, AnisotropyKernel)
        assert default_kernel.kappa(grad_phi_i=None, kappa_iso=1.5) == 1.5
        sentinel = [1, 2, 3]
        assert default_kernel.kappa(grad_phi_i=None, kappa_iso=sentinel) is sentinel


@pytest.mark.parametrize(
    ("module_name", "class_name", "expected_names"),
    [
        ("tipf.Models.binary_ac", "BinaryAllenCahn", ("phis",)),
        ("tipf.Models.kks", "KKSModel", ("phis", "c")),
    ],
)
def test_boundary_state_fields_matches_model_contract(module_name, class_name, expected_names):
    """Each call returns a fresh dict of the live state fields, in declared order."""
    model_type = getattr(importlib.import_module(module_name), class_name)
    model = object.__new__(model_type)
    model.dtype = object
    model.n_phases = len(expected_names)
    model.n_species = max(len(expected_names) - 1, 0)
    sentinels = {name: object() for name in expected_names}
    for name, value in sentinels.items():
        setattr(model, name, value)

    assert isinstance(model, ExplicitFDStepModel)
    first = model.boundary_state_fields()
    second = model.boundary_state_fields()
    assert tuple(first) == expected_names
    assert all(first[name] is sentinels[name] for name in expected_names)
    assert second == first
    assert second is not first

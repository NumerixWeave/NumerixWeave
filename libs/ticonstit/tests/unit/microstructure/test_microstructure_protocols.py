"""``ticonstit.Microstructure`` phase-field protocols are runtime-checkable; the
multiphase stubs satisfy their declared protocols and raise ``NotImplementedError``
from their main entry; ``KKSMultiphase`` holds no time-step state."""

import inspect

import pytest

from ticonstit.Microstructure.anisotropy import (
    AnisotropyKernel as AnisotropyKernelBase,
)
from ticonstit.Microstructure.anisotropy import (
    CubicAnisotropy,
    IsotropicAnisotropy,
)
from ticonstit.Microstructure.multiphase import (
    AllenCahnModel,
    CahnHilliardModel,
    KKSMultiphase,
    NestlerModel,
    SteinbachModel,
    WBMModel,
)
from ticonstit.Microstructure.protocols import (
    AnisotropyKernel,
    BinaryNonConservedPF,
    ConcentrationCouplingMixin,
    ConservedPFModel,
    MultiphaseNonConservedPF,
    NonConservedPFModel,
    PFModelBase,
)

# (stub class, declared protocols, main entry)
_STUBS = [
    (NestlerModel, (MultiphaseNonConservedPF, NonConservedPFModel, PFModelBase), "driving_force"),
    (
        SteinbachModel,
        (MultiphaseNonConservedPF, ConcentrationCouplingMixin, NonConservedPFModel, PFModelBase),
        "driving_force",
    ),
    (
        WBMModel,
        (BinaryNonConservedPF, ConcentrationCouplingMixin, NonConservedPFModel, PFModelBase),
        "functional_derivative_F_phi",
    ),
    (AllenCahnModel, (NonConservedPFModel, PFModelBase), "functional_derivative_F_phi"),
    (CahnHilliardModel, (ConservedPFModel, PFModelBase), "chemical_potential"),
]
_IDS = [cls.__name__ for cls, _, _ in _STUBS]


def test_protocols_are_runtime_checkable_against_duck_types():
    class DummyPFBase:
        dtype = float
        n_phases = 2

        def free_energy(self, phis, c_i, T): ...
        def gibbs_simplex_project(self, phis, M): ...

    class DummyNonConserved(DummyPFBase):
        def functional_derivative_F_phi(self, phis, lap_i, phase_idx): ...

    class DummyConserved(DummyPFBase):
        def chemical_potential(self, phis, c_i, T): ...

    class DummyMultiphase(DummyNonConserved):
        def driving_force(self, phis, c_i, T): ...

    class DummyBinary(DummyNonConserved): ...

    class DummyConcentration:
        def partition_concentrations(self, phis, c, T): ...
        def equilibrium_concentration(self, T): ...
        def mobility_correction(self, T, c_i, c_eq): ...
        def antitrapping(self, phis, c_i, phis_rates, grad_phi_i): ...

    class DummyAnisotropy:
        def kappa(self, grad_phi_i, kappa_iso): ...

    class EmptyObj:
        pass

    for proto, positive in [
        (PFModelBase, DummyPFBase()),
        (NonConservedPFModel, DummyNonConserved()),
        (ConservedPFModel, DummyConserved()),
        (MultiphaseNonConservedPF, DummyMultiphase()),
        (BinaryNonConservedPF, DummyBinary()),
        (ConcentrationCouplingMixin, DummyConcentration()),
        (AnisotropyKernel, DummyAnisotropy()),
    ]:
        assert isinstance(positive, proto), proto.__name__
        assert not isinstance(EmptyObj(), proto), proto.__name__


@pytest.mark.parametrize(("stub_cls", "protocols", "main_entry"), _STUBS, ids=_IDS)
def test_stub_satisfies_declared_protocols(stub_cls, protocols, main_entry):
    inst = stub_cls()
    for proto in protocols:
        assert isinstance(inst, proto), f"{stub_cls.__name__} vs {proto.__name__}"


@pytest.mark.parametrize(("stub_cls", "protocols", "main_entry"), _STUBS, ids=_IDS)
def test_stub_main_entry_raises_not_implemented(stub_cls, protocols, main_entry):
    method = getattr(stub_cls(), main_entry)
    kwargs = dict.fromkeys(inspect.signature(method).parameters)
    with pytest.raises(NotImplementedError) as exc_info:
        method(**kwargs)
    assert str(exc_info.value).strip()


def test_kks_multiphase_carries_no_time_step_state():
    class _StubCoupling:
        dtype = float
        n_phases = 2

    kks = KKSMultiphase(coupling=_StubCoupling())
    for forbidden in ("dt", "steps", "last_timestep", "step_count"):
        assert not hasattr(kks, forbidden), forbidden


def test_anisotropy_kernels_share_the_public_base():
    assert issubclass(IsotropicAnisotropy, AnisotropyKernelBase)
    assert issubclass(CubicAnisotropy, AnisotropyKernelBase)

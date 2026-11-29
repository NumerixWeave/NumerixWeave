"""ElementProtocol and CohesiveElementProtocol are structural: continuum and cohesive elements satisfy only their own."""

from typing import Any

import pytest

from tifem.Elements.protocols import CohesiveElementProtocol, ElementProtocol


class _PlainElement:
    def __init__(self):
        self.nverts = 4
        self.ndof = 12

    def get_DefGrad(self): ...
    def get_E(self): ...
    def get_B(self): ...
    def get_BNL(self): ...


class _MethodsOnly:
    def get_DefGrad(self): ...
    def get_E(self): ...
    def get_B(self): ...
    def get_BNL(self): ...


class _AttrsAndOneMethod:
    def __init__(self):
        self.nverts = 4
        self.ndof = 12

    def get_DefGrad(self): ...


class _MinimalCohesive:
    def __init__(self) -> None:
        self.nface = 8
        self.nnodes = 16
        self.ndof = 3
        self.nGP = 8
        self.max_delta: Any = None
        self.damage: Any = None

    def Calc_Inner_Force_Cohesive(self, *args: Any, **kwargs: Any) -> Any: ...

    def Calc_Element_Stiffness_Cohesive(self, *args: Any, **kwargs: Any) -> Any: ...


def test_tl_element_satisfies_element_protocol(taichi_initialized):
    from tifem.Elements import Element
    from tifem.Ref_elements import Hexahedron8R

    element = Element(Hexahedron8R())
    assert isinstance(element, ElementProtocol)
    assert element.ndof == element.nverts * element.d


def test_cohesive_elements_do_not_satisfy_element_protocol(taichi_initialized):
    from tifem.Elements import CohesiveElements

    assert not isinstance(CohesiveElements(n_elements=2), ElementProtocol)


def test_plain_class_with_the_interface_satisfies_element_protocol():
    assert isinstance(_PlainElement(), ElementProtocol)


@pytest.mark.parametrize("cls", [_MethodsOnly, _AttrsAndOneMethod])
def test_incomplete_class_fails_element_protocol(cls):
    assert not isinstance(cls(), ElementProtocol)


def test_cohesive_protocol_accepts_conformant_class_that_element_protocol_rejects():
    assert isinstance(_MinimalCohesive(), CohesiveElementProtocol)
    assert not isinstance(_MinimalCohesive(), ElementProtocol)
    assert not isinstance(_PlainElement(), CohesiveElementProtocol)

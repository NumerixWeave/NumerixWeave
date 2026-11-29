"""Thermal material laws (conduction, radiation) for heat-transfer solvers."""

from .FourierConduction import FourierConduction
from .RadiationProperties import RadiationProperties
from .ThermalBase import ThermalBase

__all__ = [
    "FourierConduction",
    "RadiationProperties",
    "ThermalBase",
]

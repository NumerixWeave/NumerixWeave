"""Multiphase phase-field physics: KKS coupling, simplex projection, anti-trapping.

Entry points: ``KKSCouplingPhysics`` and ``KKSMultiphase`` (implemented);
``AllenCahnModel``, ``CahnHilliardModel``, ``NestlerModel``, ``SteinbachModel``
and ``WBMModel`` are protocol stubs. Grid operators (``gradient`` /
``divergence``) are injected by the caller (INV-DG-1).
"""

from ticonstit.Microstructure.multiphase.allen_cahn import AllenCahnModel
from ticonstit.Microstructure.multiphase.cahn_hilliard import CahnHilliardModel
from ticonstit.Microstructure.multiphase.kks import KKSMultiphase
from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics
from ticonstit.Microstructure.multiphase.nestler import NestlerModel
from ticonstit.Microstructure.multiphase.steinbach import SteinbachModel
from ticonstit.Microstructure.multiphase.wbm import WBMModel

__all__ = [
    "AllenCahnModel",
    "CahnHilliardModel",
    "KKSCouplingPhysics",
    "KKSMultiphase",
    "NestlerModel",
    "SteinbachModel",
    "WBMModel",
]

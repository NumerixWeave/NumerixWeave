"""Compatibility shim: legacy import path for :mod:`ticonstit.EVP_Uni`.

``constitutive_model`` binds ``self.Stress_Update`` (positional, tuple-returning
``@ti.func``) by ``Stress_Update_Flag``/EOS presence and aliases ``get_Cep``.
"""

import taichi as ti

from .EVP_Uni import constitutive_model as _UnifiedConstitutiveModel


@ti.data_oriented
class constitutive_model(_UnifiedConstitutiveModel):
    """Legacy module path backed by :class:`EVP_Uni.constitutive_model`."""

    def __init__(
        self,
        StressModel,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
    ):
        super().__init__(
            StressModel,
            is_eng=is_eng,
            Stress_Update_Flag=Stress_Update_Flag,
            Use_Is=Use_Is,
            do_rate=do_rate,
            ti_type=ti_type,
        )

        if self.Stress_Update_Flag == "Cut_Plane_Visco":
            if self.StressModel.EOS is not None:
                raise ValueError(
                    "Cut_Plane_Visco update not implemented for EOS-coupled materials."
                )
            self.Stress_Update = self.Cut_Plane_Visco
            self.get_Cep = self.get_Cep_cut_plane
        elif self.Stress_Update_Flag == "Closest_Point_Projection":
            if self.StressModel.EOS is not None:
                self.Stress_Update = self.CPP_EOS
                self.get_Cep = self.get_Cep_cpp
            else:
                self.Stress_Update = self.Closest_Point_Projection
                self.get_Cep = self.get_Cep_cpp
        else:
            raise ValueError(f"Unknown Stress_Update_Flag: {self.Stress_Update_Flag}")

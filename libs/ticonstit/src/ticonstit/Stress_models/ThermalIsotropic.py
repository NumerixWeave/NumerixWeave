import taichi as ti


@ti.data_oriented
class ThermalIsotropic:
    def __init__(self, params: dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.alpha_T = float(params["thermal_expansion"]) if "thermal_expansion" in params else 0.0
        self.Cp = float(params["specific_heat"]) if "specific_heat" in params else 0.0
        self.QT = float(params["QT_factor"]) if "QT_factor" in params else 0.0
        self.k = float(params.get("k", params.get("thermal_conductivity", 0.0)))

    @ti.func
    def get_conductivity(self, T):
        """Thermal conductivity k [W/(m K)] (constant)."""
        return self.k

    @ti.func
    def get_specific_heat(self, T):
        """Specific heat Cp [J/(kg K)] (constant)."""
        return self.Cp

    @ti.func
    def get_alpha_T(self):
        """Thermal expansion coefficient alpha_T [1/K]."""
        return self.alpha_T

    @ti.func
    def get_QT(self):
        """Taylor-Quinney fraction of plastic work converted to heat (dimensionless)."""
        return self.QT

import taichi as ti


@ti.data_oriented
class StressModel:
    """Container holding separate elastic, thermal and plastic model instances for one material."""

    def __init__(
        self,
        material,
        elastic,
        thermal,
        plastic_model,
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    ):
        self.float_ti = ti_type
        self.elastic = elastic(material["Elastic"], ti_type=self.float_ti)
        self.thermal = thermal(material["Thermal"], ti_type=self.float_ti)
        self.plastic = plastic_model(material["Plastic"], ti_type=self.float_ti)

        self.PF_model = PF_model
        self.EOS = EOS
        self.get_R = self.plastic.get_R
        self.get_dR = self.plastic.get_dR
        self.get_Q = self.plastic.get_Q
        self.get_dQ = self.plastic.get_dQ
        self.get_H = self.plastic.get_H
        self.get_dH = self.plastic.get_dH
        self.eval_components = self.plastic.eval_components

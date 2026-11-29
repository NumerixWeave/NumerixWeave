"""``GTN_Uni`` construction by update flag and the default-input elastic step."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module")
def gtn_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.Stress_models import SM_factory as sm_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": "test_gtn_matrix",
        "type": "JohnsonCook",
        "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7800},
        "Thermal": {
            "thermal_expansion": 12e-6,
            "specific_heat": 450.0,
            "QT_factor": 0.9,
            "k": 50.0,
        },
        "Plastic": {
            "A": 350e6,
            "B": 275e6,
            "n": 0.36,
            "C": 0.022,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
    }
    stress_model = sm_module.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        JohnsonCook,
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    )

    out_stress = ti.Vector.field(6, dtype=ti.f64, shape=())
    out_scalars = ti.field(dtype=ti.f64, shape=(8,))
    out_converged = ti.field(dtype=ti.i32, shape=())
    ref_stress = ti.Vector.field(6, dtype=ti.f64, shape=())

    yield {
        "GTN_Uni": gtn_module,
        "stress_model": stress_model,
        "out_stress": out_stress,
        "out_scalars": out_scalars,
        "out_converged": out_converged,
        "ref_stress": ref_stress,
    }
    gc.collect()
    ti.reset()


class TestGtnStateContract:
    def test_update_flag_selects_the_tangent_and_unknown_flags_are_rejected(self, gtn_env):
        GTN_Uni = gtn_env["GTN_Uni"]
        stress_model = gtn_env["stress_model"]
        for flag, expected_cep in (
            ("Implicit", "get_Cep_implicit"),
            ("Rate_Tangent", "get_Cep_rate_tangent"),
        ):
            model = GTN_Uni.constitutive_model(
                stress_model,
                is_eng=2,
                GTN_Update_Flag=flag,
                Use_Is=False,
                do_rate=1,
                ti_type=ti.f64,
            )
            assert model.get_Cep == getattr(model, expected_cep)
            assert model.porous_potential.fstar is model.fstar
            for hook in (model.fstar, model.nucleation, model.porous_potential, model.void_growth):
                assert hook.float_ti == ti.f64
            model.reset_failed_flag()
            assert model.simulation_failed_flag[None] == 0

        with pytest.raises(ValueError):
            GTN_Uni.constitutive_model(stress_model, GTN_Update_Flag="Bogus", ti_type=ti.f64)

    def test_default_input_is_an_elastic_predictor_step_on_both_flags(self, gtn_env):
        GTN_Uni = gtn_env["GTN_Uni"]
        stress_model = gtn_env["stress_model"]
        out_stress = gtn_env["out_stress"]
        out_scalars = gtn_env["out_scalars"]
        out_converged = gtn_env["out_converged"]
        ref_stress = gtn_env["ref_stress"]

        # sub-yield uniaxial strain rate
        D_np = np.array([1e-4, -3e-5, -3e-5, 0.0, 0.0, 0.0], dtype=np.float64)
        stress0_np = np.zeros(6, dtype=np.float64)

        results = {}
        for flag in ("Implicit", "Rate_Tangent"):
            model = GTN_Uni.constitutive_model(
                stress_model,
                is_eng=2,
                GTN_Update_Flag=flag,
                Use_Is=False,
                do_rate=1,
                ti_type=ti.f64,
            )

            @ti.kernel
            def run_default():
                D = ti.Vector([D_np[i] for i in ti.static(range(6))])
                stress0 = ti.Vector([stress0_np[i] for i in ti.static(range(6))])
                inp = model._make_input(D, stress0, 0.0, 0.0, 300.0, 1e-6)
                out = model.Stress_Update(inp)
                for i in ti.static(range(6)):
                    out_stress[None][i] = out.stress[i]
                out_scalars[0] = out.peeq
                out_scalars[1] = out.f
                out_scalars[2] = out.edot
                out_scalars[3] = out.El_Temp
                out_scalars[4] = out.VM
                out_scalars[5] = out.p
                out_scalars[6] = out.dEp
                out_scalars[7] = out.dEq
                out_converged[None] = out.converged

            run_default()
            results[flag] = {
                "stress": out_stress.to_numpy().copy(),
                "scalars": out_scalars.to_numpy().copy(),
                "converged": int(out_converged[None]),
            }

        # elastic predictor reference: stress = C @ D * dt
        elastic = stress_model.elastic

        @ti.kernel
        def compute_ref():
            D = ti.Vector([D_np[i] for i in ti.static(range(6))])
            C = elastic.get_Lmat(2)
            ref = C @ D * 1e-6
            for i in ti.static(range(6)):
                ref_stress[None][i] = ref[i]

        compute_ref()
        ref_stress_np = ref_stress.to_numpy()

        for flag in ("Implicit", "Rate_Tangent"):
            res = results[flag]
            np.testing.assert_allclose(res["stress"], ref_stress_np, rtol=1e-10, atol=0.0)
            assert res["scalars"][0] == 0.0  # peeq unchanged
            assert res["scalars"][1] == 0.0  # f unchanged
            assert res["scalars"][6] == 0.0  # dEp (Aravas) zero
            assert res["scalars"][7] == 0.0  # dEq (Aravas) zero
            assert res["scalars"][3] == 300.0

        assert results["Implicit"]["converged"] == 1
        assert results["Rate_Tangent"]["converged"] == 1

        # the elastic branches pass the trial stress through unchanged on both flags
        np.testing.assert_array_equal(
            results["Implicit"]["stress"], results["Rate_Tangent"]["stress"]
        )

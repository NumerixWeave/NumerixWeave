"""``mesh.volumetric`` / ``mesh.fbar_jbar``: the F-bar HEX8 envelope and its refusals."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import MeshConfig, SimConfig

_BASE: dict[str, Any] = {
    "name": "fbar_schema",
    # the demo spall card (b = 5e-4) is above the PF-CZM onset-convexity limit for its l_ch
    "allow_pfczm_nonconvex_onset": True,
    "mesh": {"file": "unused.inp", "element_type": "hex8", "volumetric": "fbar"},
    "physics": {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        },
        "damage": {
            "enabled": True,
            "model": "phase_field",
            "pf_type": "spall",
            "solver_approach": "explicit",
            "pf_viscosity": 1.0e-8,
        },
    },
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "JohnsonCook",
            "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
            "Elastic": {"E": 210.0e9, "nu": 0.3},
            "Plastic": {
                "A": 792.0e6,
                "B": 510.0e6,
                "n": 0.26,
                "C": 0.014,
                "m": 1.03,
                "edot0": 1.0,
                "T_ref": 293.0,
                "T_melt": 1793.0,
            },
            "PF_model": {
                "pf_type": "spall",
                "params": {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 0.85e9, "b": 5e-4},
            },
        }
    ],
    "boundary_conditions": {"dirichlet": []},
    "solver": {
        "time": {"total": 1.0e-6, "dt": 1.0e-9, "integrator": {"type": "central_difference"}},
        "mechanical": {"type": "explicit_central_diff"},
    },
    "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
    "optimization": {"ti_type": "f64"},
}


def _cfg(**edits: Any) -> dict[str, Any]:
    """Deep copy of ``_BASE`` with dotted-path edits (``None`` deletes the key)."""
    raw = copy.deepcopy(_BASE)
    for path, value in edits.items():
        *parents, leaf = path.split("__")
        node = raw
        for key in parents:
            node = node[key]
        if value is None:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    return raw


class TestMeshKnob:
    def test_default_is_standard(self):
        mesh = MeshConfig(file="m.inp", element_type="hex8")
        assert mesh.volumetric == "standard"
        assert mesh.fbar_jbar is None

    def test_fbar_defaults_to_centroid(self):
        mesh = MeshConfig(file="m.inp", element_type="hex8", volumetric="fbar")
        assert mesh.fbar_jbar == "centroid"

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"volumetric": "fbar"}, {"volumetric": "fbar", "fbar_jbar": "volume_average"}],
    )
    def test_dump_round_trip(self, kwargs):
        mesh = MeshConfig(file="m.inp", element_type="hex8", **kwargs)
        again = MeshConfig.model_validate(mesh.model_dump())
        assert (again.volumetric, again.fbar_jbar) == (mesh.volumetric, mesh.fbar_jbar)

    @pytest.mark.parametrize("jbar", ["centroid", "volume_average"])
    def test_hex8_full_accepts_fbar(self, jbar):
        mesh = MeshConfig(file="m.inp", element_type="hex8", volumetric="fbar", fbar_jbar=jbar)
        assert mesh.integration == "full" and mesh.fbar_jbar == jbar

    def test_unknown_jbar_is_rejected(self):
        with pytest.raises(ValidationError):
            MeshConfig(file="m.inp", element_type="hex8", volumetric="fbar", fbar_jbar="mean")

    def test_jbar_without_fbar_is_rejected(self):
        with pytest.raises(ValidationError, match="fbar_jbar is the element dilatation"):
            MeshConfig(file="m.inp", element_type="hex8", fbar_jbar="volume_average")

    @pytest.mark.parametrize(
        ("element_type", "integration"),
        [("hex8", "reduced"), ("hex20", None), ("tet4", None), ("tet10", None)],
    )
    def test_other_elements_are_refused(self, element_type, integration):
        kwargs = {"file": "m.inp", "element_type": element_type, "volumetric": "fbar"}
        if integration is not None:
            kwargs["integration"] = integration
        with pytest.raises(ValidationError, match="requires element_type='hex8' with integration"):
            MeshConfig(**kwargs)

    def test_hourglass_one_point_is_refused(self):
        with pytest.raises(ValidationError):
            MeshConfig(
                file="m.inp",
                element_type="hex8",
                hourglass_control="deviatoric_fluctuation",
                volumetric="fbar",
            )

    def test_cohesive_block_is_refused(self):
        with pytest.raises(ValidationError, match="cohesive_block"):
            MeshConfig(file="m.inp", element_type="hex8", volumetric="fbar", cohesive_block="c")


class TestRouteEnvelope:
    def test_explicit_tl_phase_field_is_accepted(self):
        cfg = SimConfig(**_cfg())
        assert cfg.mesh.volumetric == "fbar"

    def test_eos_is_accepted(self):
        raw = _cfg()
        raw["materials"][0]["EOS"] = {"C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.0}
        assert SimConfig(**raw).mesh.volumetric == "fbar"

    def test_small_strain_is_refused(self):
        with pytest.raises(ValidationError, match="formulation='total_lagrangian'"):
            SimConfig(**_cfg(physics__mechanics__formulation="small_strain"))

    @pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
    def test_implicit_is_refused_with_the_tangent_reason(self, analysis):
        with pytest.raises(ValidationError, match=r"non-symmetric.*GMRES"):
            SimConfig(
                **_cfg(
                    physics__mechanics__analysis_type=analysis,
                    physics__damage__solver_approach="history",
                    physics__damage__pf_viscosity=None,
                    solver__mechanical=None,
                    solver__time__integrator=None,
                )
            )

    def test_explicit_without_phase_field_is_refused(self):
        with pytest.raises(ValidationError, match="MechanicalVPFIntegrator"):
            SimConfig(**_cfg(physics__damage=None))

    def test_f32_is_refused(self):
        with pytest.raises(ValidationError, match="f64"):
            SimConfig(**_cfg(optimization__ti_type="f32"))


def test_operator_factory_reads_the_fbar_mode():
    """``_fbar_mode``: None for standard kinematics, else the J_bar choice the integrators get."""
    from tifem.Sim_managers.factories import operator_factory as of

    assert of._fbar_mode(SimpleNamespace(mesh=SimpleNamespace(volumetric="standard"))) is None
    mesh = SimpleNamespace(volumetric="fbar", fbar_jbar="volume_average")
    assert of._fbar_mode(SimpleNamespace(mesh=mesh)) == "volume_average"

"""Schema for ``Elastic.model: field`` (``ElasticFieldParams`` + ``SimConfig._validate_elastic_field``)."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import ElasticFieldParams, SimConfig

C_ISO = (
    np.diag([3.0, 3.0, 3.0, 1.0, 1.0, 1.0]) + np.pad(np.ones((3, 3)), ((0, 3), (0, 3)))
).tolist()


def _raw(formulation="total_lagrangian", mat_type="Elastic", n_mat=1):
    mats = [
        {
            "id": i,
            "regions": [i],
            "type": mat_type,
            "Elastic": {"model": "field", "C_voigt": C_ISO, "rho": 1.0},
        }
        for i in range(n_mat)
    ]
    if mat_type != "Elastic":
        mats[0]["Plastic"] = {"A": 1e8, "B": 1e8, "n": 0.5}
        mats[0]["Physical"] = {"rho": 1.0, "cp": 1.0}
    raw = {
        "name": "f",
        "mesh": {"file": "m.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": formulation,
                "analysis_type": "quasi_static",
            }
        },
        "materials": mats,
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0}},
    }
    return raw


@pytest.mark.parametrize("formulation", ["total_lagrangian", "small_strain"])
def test_field_accepted_on_tl_and_small_strain(formulation):
    cfg = SimConfig(**_raw(formulation=formulation))
    assert isinstance(cfg.materials[0].Elastic, ElasticFieldParams)
    assert cfg.materials[0].Elastic.model == "field"


def test_field_rejected_on_updated_lagrangian():
    with pytest.raises(
        ValidationError, match=r"model='field' requires physics\.mechanics\.formulation"
    ):
        SimConfig(**_raw(formulation="updated_lagrangian"))


def _with_orientation(raw):
    raw["materials"][0]["orientation"] = {
        "palette": [{"input_form": "explicit_R", "R": np.eye(3).tolist()}],
        "assignments": [{"orient_id": 0, "regions": [0]}],
    }
    return raw


def test_field_orientation_rejected_under_small_strain_only():
    with pytest.raises(ValidationError, match="does not support an orientation"):
        SimConfig(**_with_orientation(_raw(formulation="small_strain")))
    # the TL route rotates the field per element: still accepted there
    SimConfig(**_with_orientation(_raw(formulation="total_lagrangian")))


def test_field_rejected_with_two_materials():
    with pytest.raises(ValidationError, match="must be the only material"):
        SimConfig(**_raw(n_mat=2))


def test_field_rejected_for_plastic_type():
    with pytest.raises(ValidationError, match="requires type='Elastic'"):
        SimConfig(**_raw(mat_type="JohnsonCook"))


def test_field_rejects_bad_C_voigt():
    with pytest.raises(ValidationError, match="not symmetric"):
        ElasticFieldParams(model="field", C_voigt=(np.triu(np.ones((6, 6))) + np.eye(6)).tolist())
    with pytest.raises(ValidationError, match="positive-definite"):
        ElasticFieldParams(model="field", C_voigt=(-np.eye(6)).tolist())
    with pytest.raises(ValidationError):
        ElasticFieldParams(model="field", C_voigt=np.eye(5).tolist())
    with pytest.raises(ValidationError):
        ElasticFieldParams(model="field", C_voigt=C_ISO, unknown=1)

"""Schema rules of ``physics.mechanics.tl_tangent='consistent'``.

The value is accepted only where the consistent tangent is assembled: total Lagrangian,
implicit, geometric stiffness on, Newton-Krylov with a nonsymmetric Krylov solver, and no
``C_PK2`` element dump. Unlike ``'exact'`` it is refused, not ignored, everywhere else.
"""

import warnings

import pytest
from _helpers.hw_tangent import raw_config
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig


def _raw(tmp_path, tl_tangent="consistent", **kwargs):
    return raw_config(tmp_path / "mesh.inp", tmp_path, tl_tangent=tl_tangent, **kwargs)


@pytest.mark.parametrize("linear_solver", ["gmres", "gmres_fused", "fgmres", "bicgstab"])
def test_nonsymmetric_krylov_solvers_are_accepted(tmp_path, linear_solver):
    config = SimConfig(**_raw(tmp_path, linear_solver=linear_solver))
    assert config.physics.mechanics.tl_tangent == "consistent"


@pytest.mark.parametrize("analysis_type", ["quasi_static", "implicit_dynamic"])
def test_implicit_analyses_are_accepted(tmp_path, analysis_type):
    SimConfig(**_raw(tmp_path, analysis_type=analysis_type))


@pytest.mark.parametrize("linear_solver", ["cg", "minres"])
def test_symmetric_krylov_solvers_are_refused(tmp_path, linear_solver):
    with pytest.raises(ValidationError, match="requires a symmetric operator"):
        SimConfig(**_raw(tmp_path, linear_solver=linear_solver))


@pytest.mark.parametrize(
    ("mechanics", "reason"),
    [
        ({"analysis_type": "explicit_dynamic"}, "assembles no Newton tangent"),
        ({"formulation": "small_strain"}, "assembles no TL tangent variant"),
        ({"geometric_stiffness": False}, "geometric_stiffness=False"),
    ],
)
def test_settings_without_tl_stress_terms_are_refused(tmp_path, mechanics, reason):
    raw = _raw(tmp_path)
    raw["physics"]["mechanics"].update(mechanics)
    with pytest.raises(ValidationError, match=reason):
        SimConfig(**raw)


def test_exact_still_only_warns_without_geometric_stiffness(tmp_path):
    raw = _raw(tmp_path, tl_tangent="exact")
    raw["physics"]["mechanics"]["geometric_stiffness"] = False
    with pytest.warns(UserWarning, match="tl_tangent='exact' has no effect"):
        SimConfig(**raw)


def test_symmetric_default_keeps_cg(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SimConfig(**_raw(tmp_path, tl_tangent="symmetric", linear_solver="cg"))


def _dump(quantities):
    return {"enabled": True, "steps": [0], "quantities": quantities}


def test_tangent_element_dump_is_refused(tmp_path):
    raw = _raw(tmp_path)
    raw["output"]["element_dump"] = _dump(["F", "PK2", "C_PK2"])
    with pytest.raises(ValidationError, match="cannot dump C_PK2"):
        SimConfig(**raw)


def test_stress_only_element_dump_is_accepted(tmp_path):
    raw = _raw(tmp_path)
    raw["output"]["element_dump"] = _dump(["F", "PK2"])
    SimConfig(**raw)

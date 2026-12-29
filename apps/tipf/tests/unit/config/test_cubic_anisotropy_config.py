"""``physics.anisotropy.kind: cubic``: its parameters, its opt-in and what refuses it.

The same combinations run serially and as x_slab; the x_slab admission refuses the others by
itself too, since the manager also takes configs that were never validated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tipf.parallel.admission import x_slab_refusals
from tipf.Sim_managers.config.schema import SimConfig

KKS = (
    Path(__file__).resolve().parents[5]
    / "examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/config.yaml"
)


def _raw(*, x_slab: bool = False, **anisotropy: Any) -> dict[str, Any]:
    raw = yaml.safe_load(KKS.read_text(encoding="utf-8"))
    block = {"kind": "cubic", "zeta": 0.05, "angle_deg": 17.0, **anisotropy}
    raw["physics"]["anisotropy"] = {k: v for k, v in block.items() if v is not None}
    raw["allow_experimental"] = True
    if x_slab:
        raw["parallel"] = {"decomposition": "x_slab"}
    return raw


def test_cubic_kks_is_an_experimental_option() -> None:
    raw = _raw()
    cfg = SimConfig.model_validate(raw)
    assert experimental_options_in_use(cfg) == ("physics.anisotropy.kind='cubic'",)
    del raw["allow_experimental"]
    with pytest.raises(ValidationError, match="allow_experimental: true"):
        SimConfig.model_validate(raw)


def test_cubic_kks_explicit_2d_is_admitted_on_x_slab() -> None:
    cfg = SimConfig.model_validate(_raw(x_slab=True))
    assert x_slab_refusals(cfg) == ()


@pytest.mark.parametrize(
    ("block", "match"),
    [
        ({"zeta": None}, r"needs physics\.anisotropy\.zeta"),
        ({"angle_deg": None}, r"needs physics\.anisotropy\.angle_deg"),
        ({"zeta": 1.0 / 15.0}, "less than"),
        ({"zeta": -0.01}, "greater than or equal"),
        ({"zeta": float("nan")}, "finite"),
        ({"angle_deg": float("inf")}, "finite"),
        ({"kind": "isotropic"}, "would be ignored"),
    ],
)
def test_bad_parameters_are_refused(block: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(_raw(**block))


@pytest.mark.parametrize("cells", [10, 11])
def test_an_interface_wider_than_one_micrometre_is_refused(cells: int) -> None:
    raw = _raw()
    raw["grid"].update(n_cells_interface=cells, space_step=1.0e-7, physical_domain=[5.0e-6] * 2)
    if cells == 10:
        SimConfig.model_validate(raw)
        return
    with pytest.raises(ValidationError, match=r"no wider than 1e-06 m"):
        SimConfig.model_validate(raw)
    raw["physics"]["anisotropy"] = {"kind": "isotropic"}
    SimConfig.model_validate(raw)


def _three_dimensional(raw: dict[str, Any]) -> None:
    raw["grid"]["dims"] = 3
    raw["grid"]["physical_domain"] = [8.0e-9, 8.0e-9, 8.0e-9]
    del raw["bc"]


@pytest.mark.parametrize("x_slab", [False, True], ids=["serial", "x_slab"])
@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_three_dimensional, r"needs grid\.dims=2"),
        (lambda raw: raw["solver"].update(kind="implicit_fd"), "'explicit_fd' only"),
        (lambda raw: raw["solver"].update(kind="imex_fd"), "'explicit_fd' only"),
        (
            lambda raw: raw["physics"].update(mechanical_coupling={"enabled": True}),
            "mechanical_coupling",
        ),
    ],
    ids=["3d", "implicit", "imex", "mechanical"],
)
def test_unqualified_combinations_are_refused(edit: Any, match: str, x_slab: bool) -> None:
    raw = _raw(x_slab=x_slab)
    edit(raw)
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("krylov", ["gmres", "fgmres"])
@pytest.mark.parametrize("update", ["explicit", "subcycled", "linearly_implicit"])
def test_cubic_is_refused_with_every_implicit_option(update: str, krylov: str) -> None:
    """The isotropic config runs on slabs with the same options, so cubic alone is refused."""
    raw = _raw(x_slab=True)
    raw["solver"].update(
        kind="implicit_fd", implicit={"concentration_update": update, "krylov": krylov}
    )
    with pytest.raises(ValidationError, match="'explicit_fd' only"):
        SimConfig.model_validate(raw)
    raw["physics"]["anisotropy"] = {"kind": "isotropic"}
    cfg = SimConfig.model_validate(raw)
    assert x_slab_refusals(cfg) == ()
    cubic = SimConfig.model_validate(_raw(x_slab=True)).physics
    (reason,) = x_slab_refusals(cfg.model_copy(update={"physics": cubic}))
    assert "x_slab runs cubic anisotropy only for 'multiphase_kks' with 'explicit_fd'" in reason


@pytest.mark.parametrize(
    ("block", "update"),
    [
        ("grid", {"dims": 3}),
        ("solver", {"kind": "implicit_fd"}),
        ("physics", {"model": "binary_allen_cahn"}),
    ],
)
def test_admission_refuses_an_unvalidated_config(block: str, update: dict[str, Any]) -> None:
    cfg = SimConfig.model_validate(_raw(x_slab=True))
    changed = cfg.model_copy(update={block: getattr(cfg, block).model_copy(update=update)})
    reasons = [r for r in x_slab_refusals(changed) if "physics.anisotropy.kind='cubic'" in r]
    assert len(reasons) == 1
    assert "'multiphase_kks' with 'explicit_fd' on a 2-D grid" in reasons[0]

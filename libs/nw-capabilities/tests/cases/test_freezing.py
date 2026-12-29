"""Cases of every application are frozen, and the run is prepared from the lock file.

A freeze compares the run that the case makes with the run that its canonical text makes. The
canonical text spells every default out, so an application that asks whether the author has set
a field must not see the defaults as set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.cases import CaseEditor
from nw_capabilities.cases.lock import CASE_NAME
from nw_capabilities.cases.running import run_frozen_case

#: One demonstration case for each way in which TiFEM solves, with the name of its mesh. All of
#: them would need every large mesh and take minutes, because a freeze reads the mesh several
#: times. TiFEM's own tests compare the canonical data of every demonstration case, without a
#: mesh.
TIFEM_DEMOS = {
    "elastic": ("00_elastic_smoke/config.yaml", "fem00_block"),
    "plasticity": ("10_qs_tl_powerlaw_plastic/config.yaml", "fem10_block"),
    "phase field": ("03_notched_bar_pff/config.yaml", "fem03_notched_bar"),
    "thermal stagger": ("05_quench_block/config.yaml", "fem05_refined_block_eighth"),
    "explicit": ("20_spall_plate_impact_explicit/config.yaml", "fem20_ofhc_plate_10mm"),
    "implicit pores": ("04b_gtn_round_bar_quasistatic/config.yaml", "fem04_round_bar_quarter"),
}
TIFFT_DEMOS = (
    "02_constrained_damage/config.yaml",
    "03_linear_elasticity_homogenization/config.yaml",
    "07_seeded_damage_npz/config.yaml",
)
TIPF_DEMOS = (
    "01a_three_phase_liquid_layer_gb_2d/config.yaml",
    "05_binary_allen_cahn_mixed_bc_3d/config.yaml",
)


def _template_of(editor: CaseEditor, app: str, demo: str) -> str:
    return next(
        template.id
        for template in editor.registry.templates(app)
        if any(evidence.reference.endswith(f"demos/{demo}") for evidence in template.evidence)
    )


def _freeze_and_prepare(
    editor: CaseEditor,
    app: str,
    template: str,
    capsys: pytest.CaptureFixture[str],
    parameters: dict[str, Any] | None = None,
) -> Path:
    """Freeze a new case, and let the run command confirm that the lock gives the same run."""
    case = editor.case_new(app, template, "study/case.yaml", parameters)
    assert case["ready"], case["findings"]
    answer = editor.case_freeze("study/case.yaml", case["sha256"], app)
    assert answer["frozen"], answer["findings"]
    lock_file = Path(answer["lock_file"])
    assert run_frozen_case(editor, lock_file, confirmed=lambda: False) == 1
    assert "the configuration made of it" in capsys.readouterr().out
    return lock_file


@pytest.mark.parametrize(("demo", "mesh"), TIFEM_DEMOS.values(), ids=TIFEM_DEMOS)
def test_a_tifem_demo_is_frozen(
    editor: CaseEditor, capsys: pytest.CaptureFixture[str], demo_meshes: Any, demo: str, mesh: str
) -> None:
    demo_meshes(mesh)
    _freeze_and_prepare(editor, "tifem", _template_of(editor, "tifem", demo), capsys)


@pytest.mark.parametrize(
    "material",
    [
        {"material": {"E": 210.0, "nu": 0.3}, "formulation": "small_strain"},
        {
            "material": {
                "E": 210.0,
                "nu": 0.3,
                "plasticity": {"sigma0": 0.35, "K": 2.1, "n": 1.0},
            }
        },
    ],
    ids=["elastic", "plastic"],
)
def test_a_generated_block_is_frozen(
    editor: CaseEditor, capsys: pytest.CaptureFixture[str], material: dict[str, Any]
) -> None:
    parameters = {"size": [1.0, 1.0, 1.0], "elements": [2, 2, 2], "strain": 0.001, **material}
    lock_file = _freeze_and_prepare(editor, "tifem", "case.generate.block", capsys, parameters)
    assert (lock_file.parent / CASE_NAME).is_file()


@pytest.mark.parametrize("demo", TIFFT_DEMOS)
def test_a_tifft_demo_is_frozen(
    editor: CaseEditor, capsys: pytest.CaptureFixture[str], demo: str
) -> None:
    pytest.importorskip("torch")
    _freeze_and_prepare(editor, "tifft", _template_of(editor, "tifft", demo), capsys)


@pytest.mark.parametrize("demo", TIPF_DEMOS)
def test_a_tipf_demo_is_frozen(
    editor: CaseEditor, capsys: pytest.CaptureFixture[str], demo: str
) -> None:
    _freeze_and_prepare(editor, "tipf", _template_of(editor, "tipf", demo), capsys)

"""The authoring state of ``physics.anisotropy.kind: cubic`` follows what the schema accepts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from nw_capabilities.contracts import DocumentEnvelope, DocumentSource, SourceFormat
from tipf.capabilities.documents import DOCUMENT_VERSION, SCHEMA_ID, evaluate_document

DEMOS = Path(__file__).resolve().parents[4] / "examples/pf/demos"
KKS = DEMOS / "01a_three_phase_liquid_layer_gb_2d/config.yaml"
BINARY = DEMOS / "05_binary_allen_cahn_mixed_bc_3d/config.yaml"
CUBIC = {"kind": "cubic", "zeta": 0.05, "angle_deg": 17.0}


def _evaluate(path: Path, *, space_step: float | None = None, **solver: Any):
    authored = yaml.safe_load(path.read_text(encoding="utf-8"))
    if space_step is not None:
        cells = [
            round(x / authored["grid"]["space_step"]) for x in authored["grid"]["physical_domain"]
        ]
        authored["grid"].update(
            space_step=space_step, physical_domain=[n * space_step for n in cells]
        )
    authored["physics"]["anisotropy"] = dict(CUBIC)
    authored["allow_experimental"] = True
    authored.setdefault("solver", {}).update(solver)
    return evaluate_document(
        DocumentEnvelope(
            app_id="tipf",
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            authored=authored,
            source=DocumentSource(format=SourceFormat.YAML, path=str(path)),
        )
    )


def _state(result: Any) -> Any:
    return next(s for s in result.ui_state if s.pointer == "/physics/anisotropy/kind")


def test_a_runnable_cubic_document_is_experimental_and_needs_no_fix() -> None:
    result = _evaluate(KKS)
    assert result.valid, [d.message for d in result.diagnostics]
    assert _state(result).state.value == "experimental"
    assert not result.suggested_fixes


@pytest.mark.parametrize(
    ("path", "edit", "reason"),
    [
        (BINARY, {}, "no anisotropy support"),
        (KKS, {"kind": "implicit_fd"}, "explicit_fd only"),
        (KKS, {"space_step": 1.0e-7}, "no wider than 1 um"),
    ],
    ids=["binary", "implicit", "wide"],
)
def test_a_refused_cubic_document_names_the_reason_and_offers_isotropic(
    path: Path, edit: dict[str, Any], reason: str
) -> None:
    result = _evaluate(path, **edit)
    assert not result.valid
    state = _state(result)
    assert state.state.value == "unsupported" and reason in state.reason
    operations = [op for fix in result.suggested_fixes for op in fix.patch.model_dump()]
    # The fix drops zeta and angle_deg with the kind; 'isotropic' refuses them.
    replaced = [op for op in operations if op["path"] == "/physics/anisotropy"]
    assert [op["value"] for op in replaced] == [CUBIC, {"kind": "isotropic"}]

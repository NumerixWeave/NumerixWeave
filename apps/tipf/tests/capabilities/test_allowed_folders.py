"""TiPF behind a service with allowed folders: no input field leads out of them."""

from __future__ import annotations

from collections.abc import Iterator
from functools import reduce
from pathlib import Path

import pytest
import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SourceFormat,
    parse_pointer,
)
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.documents import DocumentService
from nw_capabilities.services.runs import RunPreparationService
from tipf.capabilities.documents import INPUT_FILE_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"


@pytest.fixture(scope="module")
def registry() -> Iterator[ProviderRegistry]:
    registry = ProviderRegistry()
    yield registry
    registry.close()


@pytest.fixture
def policy(tmp_path: Path) -> ServicePolicy:
    """The provider works in a checkout; the cases are in an allowed folder outside it."""
    for name in ("checkout", "cases/run/checkpoints", "others/checkpoints"):
        (tmp_path / name).mkdir(parents=True)
    checkout = tmp_path / "checkout"
    return ServicePolicy(
        allowed_roots=(tmp_path / "cases",), provider_directory=checkout, own_roots=(checkout,)
    )


def _parsed(
    registry: ProviderRegistry, policy: ServicePolicy, folder: Path, restart_from: str
) -> DocumentEnvelope:
    case = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    case.update(allow_experimental=True, restart={"restart_from": restart_from})
    file = folder / "case.yaml"
    file.write_text(yaml.safe_dump(case))
    source = DocumentSource(format=SourceFormat.YAML, path=str(file))
    parsed = DocumentService(registry, policy=policy).parse("tipf", file.read_bytes(), source)
    assert parsed.document is not None, parsed.diagnostics
    return parsed.document


def test_a_restart_from_an_allowed_folder_works_in_every_call(
    registry: ProviderRegistry,
    policy: ServicePolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    cases = tmp_path / "cases"
    document = _parsed(registry, policy, cases, "run/checkpoints")
    documents = DocumentService(registry, policy=policy)
    evaluation = documents.evaluate("tipf", document)
    assert evaluation.valid, evaluation.diagnostics
    (found,) = documents.normalize("tipf", document).model_extra["resource_resolutions"]
    folder = str((cases / "run/checkpoints").resolve())
    assert found["exists"] and found["resolved"] == folder
    spec = RunPreparationService(registry, policy=policy).prepare_run("tipf", document)
    config = next(item.content for item in spec.staging if item.target == "config.yaml")
    assert yaml.safe_load(config)["restart"]["restart_from"] == folder


def test_a_restart_from_outside_is_refused_in_every_call(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    outside = str(tmp_path / "others/checkpoints")
    document = _parsed(registry, policy, tmp_path / "cases", outside)
    documents = DocumentService(registry, policy=policy)
    for call in (
        lambda: documents.evaluate("tipf", document),
        lambda: documents.normalize("tipf", document),
        lambda: RunPreparationService(registry, policy=policy).prepare_run("tipf", document),
    ):
        with pytest.raises(ServiceBoundaryError) as raised:
            call()
        assert raised.value.error.code == "path_outside_allowed_root"
        assert raised.value.error.pointer == "/restart/restart_from"


@pytest.mark.parametrize("field", INPUT_FILE_FIELDS)
def test_the_service_knows_every_input_field(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path, field: str
) -> None:
    outside = str(tmp_path / "others/checkpoints")
    document = _parsed(registry, policy, tmp_path / "cases", "run/checkpoints")
    authored = reduce(lambda value, token: {token: value}, reversed(parse_pointer(field)), outside)
    named = document.model_copy(update={"authored": authored})
    with pytest.raises(ServiceBoundaryError) as raised:
        DocumentService(registry, policy=policy).evaluate("tipf", named)
    assert raised.value.error.code == "path_outside_allowed_root"
    assert raised.value.error.pointer == field

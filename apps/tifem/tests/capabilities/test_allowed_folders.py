"""TiFEM behind a service with allowed folders: no input field leads out of them."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import replace
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import (
    SUMMARIZE_RUN_OPERATION_ID,
    DocumentEnvelope,
    DocumentSource,
    OperationRequest,
    SourceFormat,
    parse_pointer,
)
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.checks import CaseCheckService
from nw_capabilities.services.documents import DocumentService
from nw_capabilities.services.operations import OperationService
from nw_capabilities.services.runs import RunPreparationService
from tifem.capabilities.documents import INPUT_FILE_FIELDS
from tifem.capabilities.operations import MESH_INSPECT_OPERATION_ID

from ._block import block_arrays, stretched_block, write_block, write_case


@pytest.fixture(scope="module")
def registry() -> Iterator[ProviderRegistry]:
    registry = ProviderRegistry()
    yield registry
    registry.close()


@pytest.fixture
def policy(tmp_path: Path) -> ServicePolicy:
    """The provider works in a checkout; the cases are in an allowed folder outside it."""
    for name in ("checkout", "cases", "others"):
        (tmp_path / name).mkdir()
    write_block(tmp_path / "cases/block.inp")
    write_block(tmp_path / "others/block.inp")
    checkout = tmp_path / "checkout"
    return ServicePolicy(
        allowed_roots=(tmp_path / "cases",), provider_directory=checkout, own_roots=(checkout,)
    )


def _parsed(
    registry: ProviderRegistry, policy: ServicePolicy, folder: Path, mesh: str
) -> DocumentEnvelope:
    file = write_case(folder, stretched_block(mesh))
    source = DocumentSource(format=SourceFormat.YAML, path=str(file))
    parsed = DocumentService(registry, policy=policy).parse("tifem", file.read_bytes(), source)
    assert parsed.document is not None, parsed.diagnostics
    return parsed.document


def _inspection(path: Path) -> OperationRequest:
    return OperationRequest(
        app_id="tifem", operation_id=MESH_INSPECT_OPERATION_ID, input={"path": str(path)}
    )


@pytest.mark.requires_meshio
def test_a_case_with_its_mesh_beside_it_works_in_every_call(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    cases = tmp_path / "cases"
    document = _parsed(registry, policy, cases, "block.inp")
    documents = DocumentService(registry, policy=policy)
    evaluation = documents.evaluate("tifem", document)
    assert evaluation.valid, evaluation.diagnostics
    (found,) = documents.normalize("tifem", document).model_extra["resource_resolutions"]
    assert found["exists"] and found["resolved"] == str((cases / "block.inp").resolve())
    assert RunPreparationService(registry, policy=policy).prepare_run("tifem", document).argv

    inspected = OperationService(registry, policy=policy).invoke(
        "tifem", _inspection(cases / "block.inp")
    )
    assert inspected.ok, inspected.error


def test_a_mesh_outside_is_refused_in_every_call(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    outside = tmp_path / "others/block.inp"
    document = _parsed(registry, policy, tmp_path / "cases", str(outside))
    documents = DocumentService(registry, policy=policy)
    for call in (
        lambda: documents.evaluate("tifem", document),
        lambda: documents.normalize("tifem", document),
        lambda: RunPreparationService(registry, policy=policy).prepare_run("tifem", document),
        lambda: OperationService(registry, policy=policy).invoke("tifem", _inspection(outside)),
    ):
        with pytest.raises(ServiceBoundaryError) as raised:
            call()
        assert raised.value.error.code == "path_outside_allowed_root"

    file = tmp_path / "cases/case.yaml"
    assert document.source is not None
    check = CaseCheckService(registry, policy=policy).check(
        "tifem", file.read_bytes(), document.source
    )
    assert [(item.code, item.pointer) for item in check.findings] == [
        ("path_outside_allowed_root", "/mesh/file")
    ]


def _write_run(folder: Path, mesh: Path) -> None:
    """A finished step of the block, in the format that holds the fields alone."""
    step = folder / "results/step_00000000"
    step.mkdir(parents=True)
    case = {**stretched_block(str(mesh)), "output": {"directory": "results"}}
    (folder / "config.yaml").write_text(yaml.safe_dump(case))
    np.save(step / "displacement.npy", 0.001 * block_arrays()[0])
    np.savez(step / "metadata.npz", step=0, time=1.0)


def _has_node_sets(registry: ProviderRegistry, policy: ServicePolicy, run: str) -> bool:
    """Whether the summary of a run has the table that needs the mesh of the case."""
    request = OperationRequest(
        app_id="tifem", operation_id=SUMMARIZE_RUN_OPERATION_ID, input={"path": run}
    )
    result = OperationService(registry, policy=policy).invoke("tifem", request)
    assert result.ok and result.inspection is not None, result.error
    return any("node sets" in table.title for table in result.inspection.tables)


@pytest.mark.requires_meshio
def test_a_summary_reads_a_mesh_from_every_allowed_folder(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    run = tmp_path / "cases/run"
    _write_run(run, tmp_path / "others/block.inp")
    assert not _has_node_sets(registry, policy, str(run))
    both = replace(policy, allowed_roots=(tmp_path / "cases", tmp_path / "others"))
    assert _has_node_sets(registry, both, str(run))


@pytest.mark.requires_meshio
def test_an_included_file_outside_counts_with_allowed_folders_only(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    cases = tmp_path / "cases"
    (cases / "parts.inp").write_text("*INCLUDE, INPUT=../others/block.inp\n")
    _write_run(cases / "run", cases / "parts.inp")
    assert not _has_node_sets(registry, policy, str(cases / "run"))
    assert _has_node_sets(registry, ServicePolicy(provider_directory=cases), "run")


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_the_path_following_method_is_no_file(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path
) -> None:
    (tmp_path / "cases/none").symlink_to(tmp_path / "others/block.inp")
    document = _parsed(registry, policy, tmp_path / "cases", "block.inp")
    solver = {**document.authored["solver"], "path": "none"}
    document = document.model_copy(update={"authored": {**document.authored, "solver": solver}})
    evaluation = DocumentService(registry, policy=policy).evaluate("tifem", document)
    assert evaluation.valid, evaluation.diagnostics


@pytest.mark.parametrize("field", INPUT_FILE_FIELDS)
def test_the_service_knows_every_input_field(
    registry: ProviderRegistry, policy: ServicePolicy, tmp_path: Path, field: str
) -> None:
    def around(value: Any, token: str) -> Any:
        return [value] if token == "*" else {token: value}

    outside = str(tmp_path / "others/block.inp")
    document = _parsed(registry, policy, tmp_path / "cases", "block.inp")
    authored = reduce(around, reversed(parse_pointer(field)), outside)
    named = document.model_copy(update={"authored": authored})
    with pytest.raises(ServiceBoundaryError) as raised:
        DocumentService(registry, policy=policy).evaluate("tifem", named)
    assert raised.value.error.code == "path_outside_allowed_root"
    assert raised.value.error.pointer == field.replace("*", "0")

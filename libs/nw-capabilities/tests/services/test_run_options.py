"""Run options through the service: descriptor route, start request, and who may refuse them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities import machine
from nw_capabilities.contracts import (
    DocumentEnvelope,
    MachineFacts,
    RunOptions,
    RunSpec,
    SemanticVersion,
)
from nw_capabilities.process_supervisor import ProcessSupervisor
from nw_capabilities.provider_runtime import ProviderRuntimeTimeout
from nw_capabilities.server import AUTH_HEADER, create_app
from nw_capabilities.server.routes import bind_run_runtime
from nw_capabilities.services import ServiceBoundaryError
from nw_capabilities.services import run_options as run_options_module
from nw_capabilities.services.run_options import RunOptionsService
from nw_capabilities.services.runs import RunPreparationService

TOKEN = "run-options-token"
HEADERS = {AUTH_HEADER: TOKEN}
APPS = (
    "run-options",
    "machine-run-options",
    "failing-run-options",
    "wrong-run-options",
    "half-run-options",
    "long-run",
)


@pytest.fixture
def registry(registry_for: Any) -> Any:
    return registry_for(
        *(
            (app_id, f"service_provider_targets:{app_id.replace('-', '_')}_registration")
            for app_id in APPS
        )
    )


def _document(app_id: str) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id=app_id,
        schema_id="https://numerixweave.invalid/mockapp/case",
        schema_version=SemanticVersion(major=1, minor=0, patch=0),
        authored={"mode": "demo"},
    )


def _body(app_id: str, **extra: Any) -> dict[str, Any]:
    return {"app_id": app_id, "document": _document(app_id).model_dump(mode="json"), **extra}


def _states(registry: Any) -> dict[str, Any]:
    return {app.app_id: app.state for app in registry.inventory().apps}


def test_the_descriptor_is_asked_once_and_again_on_refresh(
    registry: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    count = tmp_path / "asked"
    monkeypatch.setenv("NW_CAPABILITIES_RUN_OPTIONS_COUNT", str(count))
    url = "/api/apps/run-options/run-options"
    with TestClient(create_app(TOKEN, provider_registry=registry)) as client:
        first = client.get(url, headers=HEADERS)
        assert client.get(url, headers=HEADERS).json() == first.json()
        assert count.read_text() == "asked\n"
        client.get(url, headers=HEADERS, params={"refresh": "true"})
        assert count.read_text() == "asked\nasked\n"

    assert first.status_code == 200
    assert first.json()["supported"] is True
    assert "processes" in first.json()["options_schema"]["properties"]


@pytest.mark.parametrize("tree_stop", [False, True])
def test_the_service_says_whether_torchrun_can_be_stopped(registry: Any, tree_stop: bool) -> None:
    service = RunOptionsService(registry)
    service.tree_stop = tree_stop

    descriptor = service.describe("run-options")

    assert descriptor.machine is not None
    assert descriptor.machine.tree_stop is tree_stop
    none, torchrun = descriptor.launchers
    assert none.available
    assert torchrun.available is tree_stop
    assert torchrun.unavailable_reason == ("" if tree_stop else machine.NO_TREE_STOP)


@pytest.mark.parametrize("supported", [False, True])
def test_the_running_service_asks_its_supervisor_whether_it_can_stop_torchrun(
    registry: Any, supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ProcessSupervisor, "tree_stop_supported", staticmethod(lambda: supported))

    with TestClient(create_app(TOKEN, provider_registry=registry)) as client:
        descriptor = client.get("/api/apps/run-options/run-options", headers=HEADERS).json()

    assert descriptor["machine"]["tree_stop"] is supported
    (torchrun,) = [item for item in descriptor["launchers"] if item["value"] == "torchrun"]
    assert torchrun["available"] is supported


def test_an_app_without_a_usable_descriptor_stays_available(registry: Any) -> None:
    service = RunOptionsService(registry)
    before = _states(registry)

    missing = service.describe("long-run")
    failing = service.describe("failing-run-options")

    assert (missing.supported, missing.unsupported_reason) == (
        False,
        "This app has no run options.",
    )
    assert failing.supported is False
    assert "the probe exploded" in failing.unsupported_reason
    assert _states(registry) == before


def _facts(**changes: Any) -> MachineFacts:
    facts = {"platform": "linux", "cpu_count": 8, "gpu_count": 0, "gpu_source": "none"}
    return MachineFacts(**{**facts, "torch_installed": True, **changes})


def test_a_machine_is_asked_again_until_its_gpus_are_counted(
    registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = [
        _facts(gpu_error="nvidia-smi gave no answer within 30 s"),
        _facts(gpu_count=2, gpu_source="nvidia-smi"),
    ]
    monkeypatch.setattr(run_options_module, "probe_machine", lambda: answers.pop(0))
    service = RunOptionsService(registry)

    uncounted = service.describe("machine-run-options").backends[1]
    counted = service.describe("machine-run-options")

    assert not uncounted.available
    assert "could not be counted" in uncounted.unavailable_reason
    assert counted.backends[1].available
    assert counted.machine is not None and counted.machine.gpu_count == 2
    # Both answers are used up: descriptor and facts are kept now, the facts for every app.
    assert service.describe("machine-run-options") == counted
    assert service.describe("run-options").supported


def test_a_start_whose_options_were_not_listed_in_time_can_be_repeated(
    registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def too_slow(*_args: Any, **_keywords: Any) -> Any:
        raise ProviderRuntimeTimeout("provider-call", 10.0)

    before = _states(registry)
    service = RunPreparationService(registry)
    with monkeypatch.context() as patch:
        patch.setattr(registry.workers, "invoke", too_slow)
        with pytest.raises(ServiceBoundaryError) as raised:
            service.prepare_run("run-options", _document("run-options"), RunOptions())
        assert service.run_options.describe("run-options").supported is False

    assert raised.value.status_code == 504
    assert raised.value.error.code == "provider_timeout"
    assert raised.value.error.details["method"] == "run_options"
    assert _states(registry) == before
    assert service.prepare_run("run-options", _document("run-options"), RunOptions())


def test_a_descriptor_of_another_app_is_refused(registry: Any) -> None:
    with pytest.raises(ServiceBoundaryError) as raised:
        RunOptionsService(registry).describe("wrong-run-options")

    assert raised.value.status_code == 502
    assert raised.value.error.code == "provider_output_invalid"


def test_the_descriptor_of_an_unknown_app_is_not_found(registry: Any) -> None:
    with pytest.raises(ServiceBoundaryError) as raised:
        RunOptionsService(registry).describe("missing")

    assert raised.value.status_code == 404
    assert raised.value.error.code == "capability_unavailable"


def test_options_and_the_kept_machine_facts_reach_the_provider(registry: Any) -> None:
    service = RunPreparationService(registry)
    service.run_options.tree_stop = True
    options = RunOptions(backend="cuda", processes=2, devices=(2, 0))

    spec = service.prepare_run("run-options", _document("run-options"), options)

    seen = json.loads(spec.argv[-1])
    assert RunOptions.model_validate(seen["options"]) == options
    # No machine has exactly these, so the provider did not look for itself.
    assert (seen["machine"]["cpu_count"], seen["machine"]["gpu_count"]) == (5, 3)
    assert seen["machine"]["tree_stop"] is True


def test_without_options_the_provider_gets_the_document_alone(registry: Any) -> None:
    service = RunPreparationService(registry)

    # This provider's prepare_run takes one argument and would fail with two.
    spec = service.prepare_run("half-run-options", _document("half-run-options"))

    assert spec.argv[-1] == "print('no options')"


@pytest.mark.parametrize("app_id", ["long-run", "half-run-options", "failing-run-options"])
def test_options_for_an_app_that_takes_none_are_refused(registry: Any, app_id: str) -> None:
    before = _states(registry)
    with pytest.raises(ServiceBoundaryError) as raised:
        RunPreparationService(registry).prepare_run(app_id, _document(app_id), RunOptions())

    assert raised.value.status_code == 422
    assert raised.value.error.code == "run_options_unsupported"
    failed = app_id == "failing-run-options"
    assert ("could not list" in raised.value.error.message) is failed
    assert ("the probe exploded" in raised.value.error.details["reason"]) is failed
    assert _states(registry) == before


def test_an_option_this_machine_lacks_is_refused_with_its_reason(registry: Any) -> None:
    with pytest.raises(ServiceBoundaryError) as raised:
        RunPreparationService(registry).prepare_run(
            "run-options", _document("run-options"), RunOptions(backend="metal")
        )

    error = raised.value.error
    assert error.code == "run_option_unavailable"
    assert error.message == "Metal exists on macOS only."
    assert error.details["request_pointer"] == "/options/backend"
    assert error.details["diagnostics"][0]["scope"] == "run_options"


@pytest.mark.parametrize(
    ("options", "pointer"),
    [
        ({"processes": 0}, "/processes"),
        ({"processes": "2"}, "/processes"),
        ({"gpu": 1}, "/gpu"),
        ({"launcher": "loopback"}, "/launcher"),
        ([], ""),
    ],
)
def test_malformed_options_answer_an_envelope(registry: Any, options: Any, pointer: str) -> None:
    with TestClient(create_app(TOKEN, provider_registry=registry)) as client:
        response = client.post(
            "/api/runs", headers=HEADERS, json=_body("run-options", options=options)
        )

    body = response.json()
    assert response.status_code == 422
    assert body["code"] == "run_options_invalid"
    assert body["pointer"] == ""
    assert body["details"]["reason"]
    assert body["details"]["request_pointer"] == f"/options{pointer}"
    assert body["details"]["diagnostics"][0]["pointer"] == pointer
    assert body["details"]["diagnostics"][0]["scope"] == "run_options"


def test_other_malformed_bodies_keep_their_shape_per_route(registry: Any) -> None:
    with TestClient(create_app(TOKEN, provider_registry=registry)) as client:
        start = client.post("/api/runs", headers=HEADERS, json={"app_id": "run-options"})
        recognize = client.post("/api/documents/recognize", headers=HEADERS, json={})

    assert start.status_code == 422
    assert start.json()["code"] == "run_refused"
    assert start.json()["details"]["request_pointer"] == "/document"
    assert recognize.status_code == 422
    assert "detail" in recognize.json()


def test_null_options_start_a_run_and_a_two_argument_resolver_still_works(registry: Any) -> None:
    app = create_app(TOKEN, provider_registry=registry)
    calls: list[str] = []

    def resolve(app_id: str, document: DocumentEnvelope) -> RunSpec:
        calls.append(document.app_id)
        return RunSpec(argv=(sys.executable, "-c", "pass"))

    with TestClient(app) as client:
        bind_run_runtime(app, supervisor=app.state.run_supervisor, resolve_run_spec=resolve)
        absent = client.post("/api/runs", headers=HEADERS, json=_body("run-options"))
        null = client.post("/api/runs", headers=HEADERS, json=_body("run-options", options=None))
        given = client.post(
            "/api/runs", headers=HEADERS, json=_body("run-options", options={"processes": 1})
        )

    assert (absent.status_code, null.status_code) == (202, 202)
    assert calls == ["run-options", "run-options"]
    assert given.status_code == 422
    assert given.json()["code"] == "run_options_unsupported"


def test_a_gpu_of_an_active_run_is_refused_to_a_start_with_options(
    registry: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    app = create_app(TOKEN, provider_registry=registry)

    def resolve(
        _app_id: str, _document: DocumentEnvelope, options: RunOptions | None = None
    ) -> RunSpec:
        devices = (0,) if options is None else options.devices or range(options.processes)
        return RunSpec(
            argv=(sys.executable, "-c", "import time; time.sleep(120)"),
            backend="cuda",
            cuda_visible_devices=",".join(map(str, devices)),
        )

    with TestClient(app) as client:
        bind_run_runtime(app, supervisor=app.state.run_supervisor, resolve_run_spec=resolve)

        def start(**options: Any) -> Any:
            extra = {"options": {"backend": "cuda", **options}} if options else {}
            return client.post("/api/runs", headers=HEADERS, json=_body("run-options", **extra))

        first = start()
        # A client that knows nothing of options is not refused.
        second = start()
        named = start(devices=[0])
        counted = start(processes=2)
        other = start(devices=[1])
        for run in (first, second):
            assert run.status_code == 202
            client.delete(f"/api/runs/{run.json()['run_id']}", headers=HEADERS)
        freed = start(devices=[0])

    assert (other.status_code, freed.status_code) == (202, 202)
    for response, pointer in ((named, "/devices"), (counted, "/processes")):
        body = response.json()
        assert response.status_code == 422
        assert body["code"] == "run_option_unavailable"
        assert body["message"].startswith("GPU 0 is in use by another run of this service.")
        assert "outside this service is not seen" in body["message"]
        assert body["pointer"] == ""
        assert body["details"]["request_pointer"] == f"/options{pointer}"
        (finding,) = body["details"]["diagnostics"]
        assert (finding["scope"], finding["pointer"]) == ("run_options", pointer)


@pytest.mark.parametrize(
    ("mask", "entries"),
    [
        (None, None),
        ("", ()),
        ("-1", ()),
        ("2, 3", ("2", "3")),
        ("GPU-a1,MIG-b2", ("GPU-a1", "MIG-b2")),
        ("1,-1,2", ("1",)),
        ("NoDevFiles", ()),
        ("0,abc,1", ("0",)),
    ],
)
def test_the_mask_is_read_as_cuda_reads_it(
    mask: str | None, entries: tuple[str, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(machine, "_nvidia_smi_gpu_count", lambda: (4, ""))
    if mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    facts = machine.probe_machine()

    assert machine.visible_devices() == entries
    assert facts.gpu_count == (4 if entries is None else len(entries))
    assert facts.gpu_source == ("nvidia-smi" if entries is None else "mask")


@pytest.mark.parametrize(
    ("listing", "count", "error"),
    [
        (subprocess.CompletedProcess([], 0, "GPU 0: A\n  MIG 1g\nGPU 1: B\n"), 2, ""),
        (subprocess.CompletedProcess([], 0, "No devices found.\n"), 0, ""),
        (subprocess.CompletedProcess([], 9, ""), 0, "status 9"),
        (subprocess.TimeoutExpired("nvidia-smi", 30.0), 0, "no answer within 30 s"),
        (PermissionError(), 0, "did not start"),
    ],
)
def test_no_answer_from_nvidia_smi_is_not_a_count(
    listing: Any, count: int, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(*_args: Any, **_keywords: Any) -> Any:
        if isinstance(listing, Exception):
            raise listing
        return listing

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(machine.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(machine.subprocess, "run", run)

    facts = machine.probe_machine()

    assert facts.gpu_count == count
    assert error in machine.gpu_count_error(facts)
    assert bool(machine.gpu_count_error(facts)) is bool(error)

"""Input errors in each application come back as refusals that name the field.

The applications are the installed ones, driven through the HTTP routes. A refusal must
never read as a broken installation, and the app must stay available afterwards.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from nw_capabilities.server import AUTH_HEADER, create_app

TOKEN = "document-refusal-token"
HEADERS = {AUTH_HEADER: TOKEN}
REPO_ROOT = Path(__file__).resolve().parents[4]

CASES = {
    "tifft": "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
    "tifem": "examples/fem/demos/00_elastic_smoke/config.yaml",
    "tipf": "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml",
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    # The applications resolve relative inputs from the service's working directory.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPO_ROOT)
        with TestClient(create_app(TOKEN)) as value:
            yield value


@pytest.fixture(autouse=True)
def _no_app_is_degraded_afterwards(client: TestClient) -> Iterator[None]:
    yield
    apps = client.get("/api/apps", headers=HEADERS).json()["apps"]
    assert {item["app_id"]: item["state"] for item in apps} == dict.fromkeys(CASES, "available")


def _post(client: TestClient, path: str, body: dict[str, Any]) -> Any:
    return client.post(path, headers=HEADERS, json=body)


def _parse(client: TestClient, app_id: str, text: str) -> dict[str, Any]:
    response = _post(
        client,
        f"/api/apps/{app_id}/documents/parse",
        {"content": text, "source": {"format": "yaml", "path": CASES[app_id]}},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _document(
    client: TestClient, app_id: str, change: Callable[[dict[str, Any]], None] | None = None
) -> dict[str, Any]:
    authored = yaml.safe_load((REPO_ROOT / CASES[app_id]).read_text(encoding="utf-8"))
    if change is not None:
        change(authored)
    parsed = _parse(client, app_id, yaml.safe_dump(authored, sort_keys=False))
    assert parsed["ok"], parsed["diagnostics"]
    return parsed["document"]


def _start_run(client: TestClient, app_id: str, document: dict[str, Any]) -> Any:
    return _post(client, "/api/runs", {"app_id": app_id, "document": document})


def _assert_refused(response: Any, pointer: str, *, run: bool = False) -> dict[str, Any]:
    assert response.status_code == 422, response.text
    error = response.json()
    if run:
        assert error["code"] == "run_refused"
        assert error["details"]["request_pointer"] == f"/document/authored{pointer}"
    else:
        assert error["code"] == "document_refused"
        assert error["pointer"] == pointer
    assert pointer in {item["pointer"] for item in error["details"]["diagnostics"]}
    assert error["recovery_hints"] == []
    return error


@pytest.mark.parametrize("app_id", CASES)
def test_a_repeated_key_is_refused_with_its_place(client: TestClient, app_id: str) -> None:
    text = (REPO_ROOT / CASES[app_id]).read_text(encoding="utf-8")
    parsed = _parse(client, app_id, f"{text}\nname: a_second_name\n")

    assert parsed["ok"] is False
    assert parsed.get("document") is None
    (diagnostic,) = parsed["diagnostics"]
    assert diagnostic["code"] == f"{app_id}.yaml.duplicate_key"
    assert diagnostic["pointer"] == "/name"
    assert diagnostic["span"]["start_line"] == len(text.splitlines()) + 2


@pytest.mark.parametrize("app_id", CASES)
def test_a_value_json_cannot_carry_is_refused(client: TestClient, app_id: str) -> None:
    parsed = _parse(client, app_id, "solver:\n  tolerance: .nan\n")

    assert parsed["ok"] is False
    assert parsed["diagnostics"][0]["pointer"] == "/solver/tolerance"


@pytest.mark.parametrize("app_id", CASES)
def test_an_unknown_key_is_refused_by_every_document_call(client: TestClient, app_id: str) -> None:
    document = _document(client, app_id, lambda authored: authored.update(not_a_key=1))

    evaluated = _post(
        client, f"/api/apps/{app_id}/documents/evaluate", {"document": document}
    ).json()
    assert evaluated["valid"] is False
    assert [item["pointer"] for item in evaluated["diagnostics"]] == ["/not_a_key"]

    normalized = _post(client, f"/api/apps/{app_id}/documents/normalize", {"document": document})
    _assert_refused(normalized, "/not_a_key")
    rendered = _post(
        client,
        f"/api/apps/{app_id}/documents/render",
        {"document": document, "profile": "canonical", "format": "yaml"},
    )
    _assert_refused(rendered, "/not_a_key")
    _assert_refused(_start_run(client, app_id, document), "/not_a_key", run=True)


@pytest.mark.parametrize(
    ("app_id", "section", "key", "value"),
    [
        ("tifft", "grid", "spacing", -1.0),
        ("tifft", "grid", "spacing", 0.0),
        ("tifft", "grid", "spacing", [1.0, -1.0, 1.0]),
        ("tipf", "grid", "space_step", -1.0),
    ],
)
def test_a_non_positive_spacing_is_refused(
    client: TestClient, app_id: str, section: str, key: str, value: Any
) -> None:
    document = _document(client, app_id, lambda authored: authored[section].update({key: value}))

    _assert_refused(_start_run(client, app_id, document), f"/{section}/{key}", run=True)


@pytest.mark.parametrize(
    ("app_id", "keys"),
    [("tifft", ("microstructure", "params", "path")), ("tifem", ("mesh", "file"))],
)
def test_a_missing_input_file_is_refused(
    client: TestClient, app_id: str, keys: tuple[str, ...]
) -> None:
    def point_nowhere(authored: dict[str, Any]) -> None:
        for key in keys[:-1]:
            authored = authored[key]
        authored[keys[-1]] = "no_such_input.npz"

    response = _start_run(client, app_id, _document(client, app_id, point_nowhere))

    error = _assert_refused(response, "/" + "/".join(keys), run=True)
    assert "no_such_input.npz" in str(error["details"]["diagnostics"])


def test_a_loading_control_without_a_solver_is_refused(client: TestClient) -> None:
    document = _document(
        client, "tifft", lambda authored: authored["loading"].update(control="mixed")
    )

    _assert_refused(_start_run(client, "tifft", document), "/loading/control", run=True)

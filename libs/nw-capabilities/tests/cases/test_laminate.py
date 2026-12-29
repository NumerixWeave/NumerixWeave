"""From a template to a result: the assistant sets a laminate up, a person runs it.

Two layers of equal thickness with Young's moduli of 1 and 9 GPa and no Poisson effect have an
exact answer: 5 GPa along the layers (the mean) and 1.8 GPa across them (the harmonic mean).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from nw_capabilities import cli
from nw_capabilities.cases import CaseEditor
from nw_capabilities.mcp import build_server

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

SMALL_STRAIN = 1.0e-3


def _laminate_patch() -> list[dict[str, Any]]:
    # K = E / 3 and G = E / 2 for a Poisson's ratio of zero.
    values = {
        "/name": "laminate",
        "/grid/dims": [16, 16, 16],
        "/materials/0/Elastic": {"K": 1.0 / 3.0, "G": 0.5},
        "/materials/1/Elastic": {"K": 3.0, "G": 4.5},
        "/microstructure/params/path": "laminate.npz",
        "/output/format": "npz",
        "/loading/components": [
            {"field": "eps_xx", "value": SMALL_STRAIN},
            {"field": "eps_yy", "value": 0.0},
            {"field": "eps_zz", "value": SMALL_STRAIN},
            {"field": "eps_xy", "value": 0.0},
            {"field": "eps_yz", "value": 0.0},
            {"field": "eps_zx", "value": 0.0},
        ],
    }
    return [{"op": "replace", "path": path, "value": value} for path, value in values.items()]


def _set_up(editor: CaseEditor) -> dict[str, Any]:
    """What an assistant does, over MCP; returns the answer of the freeze."""

    async def talk() -> dict[str, Any]:
        async with Client(build_server(editor)) as client:

            async def call(name: str, **values: Any) -> dict[str, Any]:
                result = await client.call_tool(name, values)
                assert not result.is_error, result.content
                return json.loads(result.content[0].text)

            templates = await call("app_describe", app="tifft", topic="templates")
            template = next(
                item["id"] for item in templates["items"] if "homogenization" in item["file"]
            )
            cell = await call("resource_inspect", path="laminate.npz", app="tifft")
            assert "Voxel phases" in [table["title"] for table in cell["tables"]]
            new = await call("case_new", app="tifft", template=template, path="laminate.yaml")
            changed = await call(
                "case_patch", path="laminate.yaml", sha256=new["sha256"], patch=_laminate_patch()
            )
            assert changed["written"] and changed["ready"], changed["findings"]
            return await call("case_freeze", path="laminate.yaml", sha256=changed["sha256"])

    return asyncio.run(talk())


def _run_command(lock_file: str) -> list[str]:
    return [sys.executable, "-m", "nw_capabilities", "run", lock_file]


def _type_in_a_terminal(lock_file: str, typed: str) -> tuple[int, str]:
    """Run the command in a terminal of its own and type one line."""
    import pty

    master, slave = pty.openpty()
    process = subprocess.Popen(
        _run_command(lock_file), stdin=slave, stdout=slave, stderr=subprocess.STDOUT
    )
    os.close(slave)
    os.write(master, f"{typed}\n".encode())
    shown = b""
    try:
        while chunk := os.read(master, 4096):
            shown += chunk
    except OSError:  # Linux reports the closed terminal this way
        pass
    os.close(master)
    return process.wait(timeout=60), shown.decode(errors="replace")


@pytest.fixture
def frozen(editor: CaseEditor, case_folder: Path) -> dict[str, Any]:
    layers = np.zeros((16, 16, 16), dtype=np.int32)
    layers[:, :, 8:] = 1
    np.savez(case_folder / "laminate.npz", phase=layers)
    answer = _set_up(editor)
    assert answer["frozen"]
    return answer


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
def test_the_laminate_gives_its_exact_moduli(
    frozen: dict[str, Any], editor: CaseEditor, capsys: pytest.CaptureFixture[str]
) -> None:
    status, shown = _type_in_a_terminal(frozen["lock_file"], "run")
    assert status == 0, shown
    assert "laminate.npz" in shown and "Completed." in shown

    (run,) = (Path(frozen["lock_file"]).parent / "runs").iterdir()
    (result,) = (run / "results").glob("*.npz")
    with np.load(result) as fields:
        stress = fields["stress"].reshape(-1, 3, 3).mean(axis=0)
    assert stress[0, 0] / SMALL_STRAIN == pytest.approx(5.0, rel=1.0e-6)
    assert stress[2, 2] / SMALL_STRAIN == pytest.approx(1.8, rel=1.0e-6)

    # The assistant reads the same numbers, from the lock file or from the run folder.
    summary = editor.result_summarize(frozen["lock_file"])
    assert summary["run"] == str(run) and summary == editor.result_summarize(str(run))
    (averages,) = [item for item in summary["tables"] if item["title"].startswith("Volume")]
    row = dict(zip(averages["columns"], averages["rows"]["items"][-1], strict=True))
    assert row["stress xx"] / SMALL_STRAIN == pytest.approx(5.0, rel=1.0e-6)
    assert row["stress zz"] / SMALL_STRAIN == pytest.approx(1.8, rel=1.0e-6)
    facts = {item["label"]: item["value"] for item in summary["facts"]}
    assert facts["Finished"] is True and facts["Converged"] is True
    assert cli.main(["results", str(run)]) == 0
    assert json.loads(capsys.readouterr().out)["run"] == str(run)

    (run / "config.yaml").write_text((run / "config.yaml").read_text("utf-8") + "# edited\n")
    assert "not the one that was frozen" in editor.result_summarize(str(run))["notes"][0]


def test_no_run_starts_without_a_person_or_after_a_change(
    frozen: dict[str, Any], case_folder: Path
) -> None:
    lock_file = frozen["lock_file"]
    piped = subprocess.run(
        _run_command(lock_file), input="run\n", capture_output=True, text=True, check=False
    )
    assert piped.returncode == 2 and "in a terminal" in piped.stderr

    layers = np.zeros((16, 16, 16), dtype=np.int32)
    layers[:, :, 4:] = 1
    np.savez(case_folder / "laminate.npz", phase=layers)
    changed = subprocess.run(
        _run_command(lock_file), input="run\n", capture_output=True, text=True, check=False
    )
    assert changed.returncode == 2 and "laminate.npz has changed" in changed.stderr
    assert not (Path(lock_file).parent / "runs").exists()


@pytest.mark.skipif(os.name == "nt", reason="needs a pseudo-terminal")
def test_any_other_answer_starts_nothing(frozen: dict[str, Any]) -> None:
    status, shown = _type_in_a_terminal(frozen["lock_file"], "no")
    assert status == 1 and "Nothing was started." in shown
    assert not (Path(frozen["lock_file"]).parent / "runs").exists()

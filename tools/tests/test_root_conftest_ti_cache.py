"""Path logic of the Taichi offline cache set up by the repository-root ``conftest.py``.

pytest-xdist is not needed: the worker id is faked through ``PYTEST_XDIST_WORKER`` or
a ``workerinput`` attribute, the two places a real worker carries it.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

_CONFTEST = Path(__file__).resolve().parents[2] / "conftest.py"


@pytest.fixture(scope="module")
def root_conftest():
    spec = importlib.util.spec_from_file_location("nw_root_conftest_under_test", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cache_env(root_conftest, monkeypatch):
    """Isolate the cache variables and the module state; release locks and temp dirs after."""
    for name in (
        "TI_OFFLINE_CACHE",
        "TI_OFFLINE_CACHE_FILE_PATH",
        "TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES",
        "PYTEST_XDIST_WORKER",
        "NW_TEST_TI_CACHE",
    ):
        # setenv first so monkeypatch restores the original even after the code
        # under test writes os.environ directly.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    state = root_conftest._ti_cache_state
    saved = dict(state)
    state.update(lock=None, tmp=None, path=None, cleared=False)
    yield root_conftest
    root_conftest.pytest_unconfigure(None)
    state.clear()
    state.update(saved)


def test_worker_id_comes_from_workerinput_or_environment(root_conftest, monkeypatch):
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert root_conftest._xdist_worker_id(SimpleNamespace()) is None
    assert root_conftest._xdist_worker_id(SimpleNamespace(workerinput={"workerid": "gw3"})) == "gw3"
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw1")
    assert root_conftest._xdist_worker_id(SimpleNamespace()) == "gw1"


def test_worker_uses_its_own_locked_subdirectory(cache_env, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    monkeypatch.setenv("TI_OFFLINE_CACHE", "1")
    monkeypatch.setenv("TI_OFFLINE_CACHE_FILE_PATH", str(run_dir))
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw2")

    cache_env._configure_ti_cache(SimpleNamespace())

    assert os.environ["TI_OFFLINE_CACHE_FILE_PATH"] == str(run_dir / "gw2")
    assert os.environ["TI_OFFLINE_CACHE"] == "1"
    assert (run_dir / "gw2" / ".lock").is_file()
    assert cache_env._ti_cache_state["lock"] is not None
    assert cache_env._ti_cache_state["tmp"] is None


def test_workers_get_distinct_directories(root_conftest, tmp_path):
    first = root_conftest._worker_cache_dir(tmp_path, "gw0")
    second = root_conftest._worker_cache_dir(tmp_path, "gw1")
    assert first != second
    assert first.parent == second.parent == tmp_path


def test_worker_falls_back_to_a_temporary_directory_when_locked(cache_env, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    monkeypatch.setenv("TI_OFFLINE_CACHE", "1")
    monkeypatch.setenv("TI_OFFLINE_CACHE_FILE_PATH", str(run_dir))
    held = cache_env._lock_dir(run_dir / "gw0")
    assert held is not None
    try:
        cache_env._configure_ti_cache(SimpleNamespace(workerinput={"workerid": "gw0"}))
        path = Path(os.environ["TI_OFFLINE_CACHE_FILE_PATH"])
        assert path == cache_env._ti_cache_state["tmp"]
        assert run_dir not in path.parents
    finally:
        held.close()


def test_worker_leaves_the_environment_alone_when_the_cache_is_off(cache_env, monkeypatch):
    monkeypatch.setenv("TI_OFFLINE_CACHE", "0")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    cache_env._configure_ti_cache(SimpleNamespace())
    assert os.environ["TI_OFFLINE_CACHE"] == "0"
    assert "TI_OFFLINE_CACHE_FILE_PATH" not in os.environ
    assert cache_env._ti_cache_state["path"] is None


def test_library_digest_is_the_sha256_prefix_and_is_memoised(root_conftest, tmp_path, monkeypatch):
    lib = tmp_path / "taichi_python.cpython-313-darwin.so"
    lib.write_bytes(b"fake core library")
    memo = tmp_path / "cache" / "core-digests.json"

    digest = root_conftest._library_digest(lib, memo)

    assert digest == hashlib.sha256(b"fake core library").hexdigest()[:12]
    entry = json.loads(memo.read_text())[str(lib.resolve())]
    stat = lib.stat()
    assert entry == {
        "key": f"{lib.resolve()}|{stat.st_size}|{stat.st_mtime_ns}",
        "digest": digest,
    }

    def no_rehash(*args, **kwargs):
        raise AssertionError("an unchanged library was hashed again")

    monkeypatch.setattr(hashlib, "sha256", no_rehash)
    assert root_conftest._library_digest(lib, memo) == digest
    monkeypatch.undo()

    lib.write_bytes(b"rebuilt core library, same commit id")
    assert (
        root_conftest._library_digest(lib, memo)
        == (hashlib.sha256(b"rebuilt core library, same commit id").hexdigest()[:12])
    )


def test_library_digest_falls_back_to_nolib(root_conftest, tmp_path):
    memo = tmp_path / "core-digests.json"
    assert root_conftest._library_digest(None, memo) == "nolib"
    assert root_conftest._library_digest(tmp_path / "missing.so", memo) == "nolib"
    memo.write_text("not json")
    lib = tmp_path / "taichi_python.so"
    lib.write_bytes(b"x")
    assert root_conftest._library_digest(lib, memo) == hashlib.sha256(b"x").hexdigest()[:12]


def test_core_library_is_found_from_the_core_module_file(root_conftest, tmp_path):
    extension = tmp_path / "ext" / "taichi_python.cpython-313-darwin.so"
    extension.parent.mkdir()
    extension.write_bytes(b"")
    assert root_conftest._core_library_path(str(extension)) == extension

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "taichi_python.pyd").write_bytes(b"")
    assert root_conftest._core_library_path(str(package / "__init__.py")) == (
        package / "taichi_python.pyd"
    )

    assert root_conftest._core_library_path(None) is None
    assert root_conftest._core_library_path(str(tmp_path / "empty" / "__init__.py")) is None


def test_engine_key_carries_the_library_digest(root_conftest, tmp_path):
    key = root_conftest._engine_key(tmp_path)
    memo = tmp_path / "core-digests.json"
    if memo.exists():
        digests = [entry["digest"] for entry in json.loads(memo.read_text()).values()]
        assert any(f"-{digest}-" in key for digest in digests)
    else:
        assert "-nolib-" in key

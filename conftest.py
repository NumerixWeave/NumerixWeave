"""Repository-wide pytest setup, loaded before every member's own ``conftest.py``.

Loads ``tools/pytest_plugins/nw_taichi_reset_patch.py`` by file path (the repository
root is not on ``sys.path`` under ``--import-mode=importlib``) and applies it before
any test module creates a Taichi field. See that module for what it changes and how
to disable it.

Also provides the ``demo_meshes`` fixture: the FEM demo meshes are generated from
``examples/meshes.json`` rather than committed, and a test that reads one asks for it
by manifest name.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_PLUGIN_NAME = "nw_taichi_reset_patch"
_PLUGIN_PATH = Path(__file__).resolve().parent / "tools" / "pytest_plugins" / f"{_PLUGIN_NAME}.py"


def _load_plugin():
    module = sys.modules.get(_PLUGIN_NAME)
    if module is None:
        spec = importlib.util.spec_from_file_location(_PLUGIN_NAME, _PLUGIN_PATH)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {_PLUGIN_PATH}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PLUGIN_NAME] = module
        spec.loader.exec_module(module)
    module.apply()
    return module


_plugin = _load_plugin()


@pytest.fixture(scope="module")
def bit_identity_init_kwargs():
    """Bit identity needs fixed operation order. Fast math permits reassociation."""
    return {"fast_math": False}


@pytest.fixture
def bit_identity_env(monkeypatch):
    """Use strict math across runtime resets inside a test."""
    monkeypatch.setenv("TI_FAST_MATH", "0")


@pytest.fixture
def bit_identity_cpu(taichi_initialized, bit_identity_init_kwargs):
    """Give an exact comparison its own CPU/f64 runtime, then restore the session default."""
    import gc

    if not taichi_initialized:
        pytest.skip("Taichi not available")
    import taichi as ti

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    yield
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


# Taichi offline kernel cache for local test runs. Taichi's default cache directory
# (~/.cache/taichi) is shared by every process on the machine and is not safe against
# concurrent writers (lessons L404, L230), so suites either turned the cache off or ran
# exposed to that. When the environment sets neither TI_OFFLINE_CACHE nor
# TI_OFFLINE_CACHE_FILE_PATH (cluster jobs set both), a run gets a cache directory of
# its own:
#
#   ~/.cache/numerixweave/test-ticache/<checkout>/<engine>/<member>
#
# held under an exclusive lock for the whole run, or a temporary directory removed at
# the end when another run holds that lock. <engine> names everything that makes
# compiled kernels of one install unusable by another: the Taichi distribution
# (``taichi`` or ``nw-engine``), its version and build commit, a digest of the
# installed core library, the Python minor version and the platform. The build commit
# is fixed when the engine's build is configured, so a rebuilt wheel can report the
# old one; the digest (sha256 of ``taichi_python*.so``/``.pyd``, first 12 hex digits,
# ``nolib`` when the library cannot be found) separates such builds. It is memoised in
# test-ticache/core-digests.json keyed on the library's path, size and mtime_ns, so
# an unchanged library is hashed once. Taichi's own cache key adds the kernel code
# and the compile settings (arch, default_fp, fast_math, optimisation flags), so
# those need no directory of their own.
#
# pytest-xdist workers inherit the controller's TI_OFFLINE_CACHE_FILE_PATH, and
# workers writing one directory are concurrent writers again. A worker (``gwN``)
# therefore uses <dir>/<worker id> under the inherited directory, whoever set it,
# with the same rule: an exclusive lock on that subdirectory, or a temporary
# directory when it is held. A worker leaves the environment alone when
# TI_OFFLINE_CACHE is 0 or no cache directory was inherited.
#
# NW_TEST_TI_CACHE selects the behaviour:
#   unset or 1  the persistent directory above
#   clear       empty that directory first, then use it (a stale or corrupt entry)
#   session     a temporary directory every run
#   0           leave the environment untouched (Taichi's defaults)
_TI_CACHE_ENV = "NW_TEST_TI_CACHE"
_ti_cache_state = {"lock": None, "tmp": None, "path": None, "cleared": False}


def _member_key(config) -> str:
    root = Path(__file__).resolve().parent
    for arg in config.args:
        path = (Path(config.invocation_params.dir) / arg.split("::")[0]).resolve()
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            continue
        if len(parts) >= 2 and parts[0] in ("libs", "apps"):
            return f"{parts[0]}-{parts[1]}"
        if parts:
            return parts[0]
    return "workspace"


def _core_library_path(core_file) -> "Path | None":
    """The Taichi core shared library, given ``taichi._lib.core.__file__``.

    In current wheels the core module is the extension itself
    (``taichi_python*.so`` / ``.pyd``); if it is a package instead, the library is
    looked up next to its ``__init__``.
    """
    if not core_file:
        return None
    path = Path(core_file)
    if path.suffix in (".so", ".pyd", ".dylib") and path.is_file():
        return path
    for pattern in ("taichi_python*.so", "taichi_python*.pyd", "taichi_python*.dylib"):
        found = sorted(path.parent.glob(pattern))
        if found:
            return found[0]
    return None


def _library_digest(lib, memo_file) -> str:
    """First 12 hex digits of the sha256 of ``lib``, or ``"nolib"``.

    The digest is memoised in ``memo_file`` (JSON) keyed on the library's path, size
    and mtime_ns, so an unchanged library is hashed once. A missing or unreadable
    memo is rebuilt; a memo that cannot be written only costs a rehash next time.
    The memo is replaced atomically because concurrent runs share it.
    """
    import hashlib
    import json
    import os
    import tempfile

    if lib is None:
        return "nolib"
    try:
        lib = Path(lib).resolve()
        stat = lib.stat()
    except OSError:
        return "nolib"
    key = f"{lib}|{stat.st_size}|{stat.st_mtime_ns}"
    memo_file = Path(memo_file)
    try:
        memo = json.loads(memo_file.read_text())
        if not isinstance(memo, dict):
            memo = {}
    except (OSError, ValueError):
        memo = {}
    entry = memo.get(str(lib))
    if isinstance(entry, dict) and entry.get("key") == key and entry.get("digest"):
        return str(entry["digest"])
    sha = hashlib.sha256()
    try:
        with open(lib, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                sha.update(chunk)
    except OSError:
        return "nolib"
    digest = sha.hexdigest()[:12]
    memo[str(lib)] = {"key": key, "digest": digest}
    try:
        memo_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=memo_file.parent, prefix=".core-digests-")
        with os.fdopen(fd, "w") as handle:
            json.dump(memo, handle, indent=1, sort_keys=True)
        os.replace(tmp, memo_file)
    except OSError:
        pass
    return digest


def _engine_key(cache_root=None) -> str:
    """Taichi distribution, version, build commit, core library digest, Python and platform.

    ``cache_root`` holds the digest memo; without it the library is hashed every call.
    """
    import importlib.metadata
    import platform

    dists = []
    for name in ("taichi", "nw-engine"):
        try:
            dists.append(f"{name}-{importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    try:
        from taichi._lib import core
    except Exception:  # no Taichi
        core = None
    try:
        commit = core.get_commit_hash()[:12]
    except Exception:  # no Taichi, or a build without the accessor
        commit = "nocommit"
    try:
        lib = _core_library_path(getattr(core, "__file__", None))
    except OSError:
        lib = None
    if cache_root is None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            libdigest = _library_digest(lib, Path(tmp) / "core-digests.json")
    else:
        libdigest = _library_digest(lib, Path(cache_root) / "core-digests.json")
    dist = "+".join(dists) or "no-taichi"
    python = f"py{sys.version_info.major}.{sys.version_info.minor}"
    return f"{dist}-{commit}-{libdigest}-{python}-{sys.platform}-{platform.machine()}"


def _xdist_worker_id(config) -> "str | None":
    """The pytest-xdist worker id (``gw0``, ...) of this process, or None outside a worker."""
    import os

    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict) and workerinput.get("workerid"):
        return str(workerinput["workerid"])
    return os.environ.get("PYTEST_XDIST_WORKER") or None


def _worker_cache_dir(parent, worker_id: str) -> Path:
    """The cache directory of one xdist worker under the run's directory ``parent``."""
    return Path(parent) / worker_id


def _lock_dir(path: Path):
    """Create ``path`` and take an exclusive lock on it; the open lock file, or None if held."""
    import fcntl

    try:
        path.mkdir(parents=True, exist_ok=True)
        lock = open(path / ".lock", "w")  # noqa: SIM115 - held until unconfigure
    except OSError:
        return None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return None
    return lock


def _set_cache_env(path: Path) -> None:
    import os

    _ti_cache_state["path"] = path
    os.environ["TI_OFFLINE_CACHE"] = "1"
    os.environ["TI_OFFLINE_CACHE_FILE_PATH"] = str(path)
    os.environ.setdefault("TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES", "2000000000")


def _temporary_cache_dir() -> Path:
    import tempfile

    path = Path(tempfile.mkdtemp(prefix="nw-test-ticache-"))
    _ti_cache_state["tmp"] = path
    return path


def _configure_worker_ti_cache(worker_id: str) -> None:
    """Move an xdist worker off the inherited cache directory onto ``<dir>/<worker id>``."""
    import os

    if os.environ.get("TI_OFFLINE_CACHE", "1").strip() == "0":
        return
    inherited = os.environ.get("TI_OFFLINE_CACHE_FILE_PATH")
    if not inherited:
        return
    path = _worker_cache_dir(inherited, worker_id)
    lock = _lock_dir(path)
    if lock is None:
        path = _temporary_cache_dir()
    else:
        _ti_cache_state["lock"] = lock
    _set_cache_env(path)


def _configure_ti_cache(config) -> None:
    import hashlib
    import os
    import shutil

    mode = os.environ.get(_TI_CACHE_ENV, "1").strip().lower()
    if mode in ("0", "off", "false", "no"):
        return
    worker_id = _xdist_worker_id(config)
    if worker_id is not None:
        _configure_worker_ti_cache(worker_id)
        return
    if os.environ.get("TI_OFFLINE_CACHE") or os.environ.get("TI_OFFLINE_CACHE_FILE_PATH"):
        return
    path = None
    if mode != "session":
        checkout = hashlib.sha1(str(Path(__file__).resolve().parent).encode()).hexdigest()[:12]
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        root = base / "numerixweave" / "test-ticache"
        candidate = root / checkout / _engine_key(root) / _member_key(config)
        lock = _lock_dir(candidate)
        if lock is not None:
            _ti_cache_state["lock"] = lock
            path = candidate
            if mode == "clear":
                for entry in path.iterdir():
                    if entry.name == ".lock":
                        continue
                    if entry.is_dir():
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
                _ti_cache_state["cleared"] = True
    if path is None:
        path = _temporary_cache_dir()
    _set_cache_env(path)


def pytest_report_header(config):
    path = _ti_cache_state["path"]
    if path is None:
        return None
    kind = "temporary" if _ti_cache_state["tmp"] is not None else "persistent"
    note = ", cleared" if _ti_cache_state["cleared"] else ""
    return f"taichi offline cache: {path} ({kind}{note}; {_TI_CACHE_ENV}=clear empties it)"


def pytest_configure(config):
    import os

    if not config.pluginmanager.is_registered(_plugin):
        config.pluginmanager.register(_plugin, _PLUGIN_NAME)
    # Runs that tests start through the capability service write neither the kernel folders
    # of the user nor the cache directory of this pytest process.
    os.environ.setdefault("NW_KEEP_KERNELS", "0")
    _configure_ti_cache(config)


def pytest_unconfigure(config):
    import shutil

    if _ti_cache_state["tmp"] is not None:
        shutil.rmtree(_ti_cache_state["tmp"], ignore_errors=True)
        _ti_cache_state["tmp"] = None
    if _ti_cache_state["lock"] is not None:
        _ti_cache_state["lock"].close()
        _ti_cache_state["lock"] = None


_GEN_ALL_MESHES = Path(__file__).resolve().parent / "tools" / "gen_all_meshes.py"


def _gen_all_meshes():
    module = sys.modules.get("gen_all_meshes")
    if module is None:
        spec = importlib.util.spec_from_file_location("gen_all_meshes", _GEN_ALL_MESHES)
        module = importlib.util.module_from_spec(spec)
        sys.modules["gen_all_meshes"] = module
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def demo_meshes():
    """Return ``ensure(*names)``, which builds the named demo meshes that are missing.

    The meshes are written to their demo paths (gitignored), so a later session finds
    them and skips the work. gmsh is in the workspace ``dev`` group; in an environment
    synced without it, a test whose mesh needs gmsh skips with a reason that says so.
    With ``NW_REQUIRE_GMSH=1`` that test fails instead. A failing generator errors.
    """
    module = _gen_all_meshes()

    def ensure(*names: str) -> None:
        try:
            module.ensure(names)
        except module.GmshMissing as exc:
            if module.gmsh_required():
                pytest.fail(f"{module.REQUIRE_GMSH_ENV}=1 and {exc}", pytrace=False)
            pytest.skip(
                f"gmsh missing (environment without the workspace dev group): {exc} "
                f"Set {module.REQUIRE_GMSH_ENV}=1 to make this a failure."
            )

    return ensure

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


def pytest_configure(config):
    if not config.pluginmanager.is_registered(_plugin):
        config.pluginmanager.register(_plugin, _PLUGIN_NAME)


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

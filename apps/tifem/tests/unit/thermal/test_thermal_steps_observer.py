"""The thermal-step observer attributes field reads when the cwd is a symlinked path."""

import importlib
import sys

import taichi as ti
from _helpers.thermal_steps import observe_thermal_step


def test_callsite_attribution_survives_symlinked_cwd(tmp_path, monkeypatch):
    real_root = tmp_path / "real"
    source_dir = real_root / "apps" / "tifem" / "src"
    source_dir.mkdir(parents=True)
    (source_dir / "symlink_probe_mod.py").write_text("def read(field):\n    return field[0]\n")
    link_root = tmp_path / "link"
    link_root.symlink_to(real_root, target_is_directory=True)

    # The module is imported through the logical path, as PYTHONPATH entries are.
    monkeypatch.syspath_prepend(str(link_root / "apps" / "tifem" / "src"))
    monkeypatch.chdir(link_root)
    probe = importlib.import_module("symlink_probe_mod")
    monkeypatch.delitem(sys.modules, "symlink_probe_mod")

    field = ti.field(ti.f64, shape=1)
    with observe_thermal_step(callsites=True) as events:
        probe.read(field)

    sites = [key for key in events if key.startswith("site:")]
    assert sites == ["site:__getitem__:apps/tifem/src/symlink_probe_mod.py:2:read"]

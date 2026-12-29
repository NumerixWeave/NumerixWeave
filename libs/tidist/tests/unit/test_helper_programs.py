"""Static rules for the rank programs under ``tests/_helpers`` and the test-only switches.

- A module that defines a Taichi kernel or func must not use ``from __future__ import
  annotations``: Taichi reads kernel annotations at runtime and refuses strings ("Invalid
  type annotation"), and a kernel defined inside a function only fails when it is first
  called, on a GPU machine. Each helper module is imported (its future imports are then
  visible as the module attribute ``annotations``) and its source is parsed for
  ``@ti.kernel`` / ``@ti.func`` decorators at any depth.
- ``TIDIST_TEST_SHARED_GPU`` (several ranks on one GPU) is read only under ``tests/``.
"""

import __future__

import ast
import importlib.util
import pathlib

import pytest

TESTS = pathlib.Path(__file__).resolve().parents[1]
HELPERS = sorted((TESTS / "_helpers").glob("*.py"))
SRC = TESTS.parent / "src"


def _defines_taichi_kernels(source: str) -> bool:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                target = decorator.func if isinstance(decorator, ast.Call) else decorator
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr in ("kernel", "func", "real_func")
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "ti"
                ):
                    return True
    return False


def _import(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(f"_helper_probe_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_there_are_helper_modules_with_taichi_kernels():
    assert HELPERS
    assert any(_defines_taichi_kernels(p.read_text()) for p in HELPERS)


@pytest.mark.parametrize("path", HELPERS, ids=lambda p: p.stem)
def test_a_helper_defining_taichi_kernels_has_no_postponed_annotations(path):
    module = _import(path)
    postponed = getattr(module, "annotations", None) is __future__.annotations
    if _defines_taichi_kernels(path.read_text()):
        assert not postponed, (
            f"{path.name} defines Taichi kernels or funcs and imports "
            "'from __future__ import annotations': Taichi refuses string annotations"
        )


def test_the_detector_sees_a_nested_kernel():
    source = "def case(ti):\n    @ti.kernel\n    def write(a: ti.types.ndarray()):\n        pass\n"
    assert _defines_taichi_kernels(source)
    assert not _defines_taichi_kernels("def case():\n    return 1\n")


def test_src_never_reads_the_shared_gpu_test_switch():
    hits = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and b"TIDIST_TEST_SHARED_GPU" in p.read_bytes()
    ]
    assert hits == []

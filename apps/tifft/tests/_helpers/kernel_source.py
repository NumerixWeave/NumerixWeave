"""Load single Taichi kernels from a tifft source file without importing ``tifft``.

``import tifft`` needs torch. A kernel that uses only Taichi and the ``tisolvers``
reductions can still be tested without it: its source is copied unchanged into a small
module of its own, so the test runs the shipped lines and not a second copy of them.
"""

import ast
import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "tifft"
_HEADER = "import taichi as ti\n\nfrom tisolvers.utils.reductions import finite_as, isnan_as\n\n\n"


def _segment(source: str, body: list, name: str) -> str:
    """The lines of the function ``name`` in ``body``, decorators included."""
    (node,) = [n for n in body if isinstance(n, ast.FunctionDef) and n.name == name]
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return "\n".join(source.splitlines()[first - 1 : node.end_lineno]) + "\n"


def load_kernels(relative: str, names, out_dir: Path, *, cls: str | None = None):
    """A module holding ``names`` from ``src/tifft/<relative>``.

    With ``cls`` they are methods of that class and the module holds one class ``Holder``
    with just these methods; the caller sets the attributes they read.
    """
    source = (_SRC / relative).read_text(encoding="utf-8")
    body = ast.parse(source).body
    text = _HEADER
    if cls is not None:
        (owner,) = [n for n in body if isinstance(n, ast.ClassDef) and n.name == cls]
        body = owner.body
        text += "@ti.data_oriented\nclass Holder:\n"
    text += "\n\n".join(_segment(source, body, name) for name in names)
    module_name = f"kernels_of_{Path(relative).stem}"
    path = out_dir / f"{module_name}.py"
    path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # Taichi looks the kernel source up by module
    spec.loader.exec_module(module)
    return module

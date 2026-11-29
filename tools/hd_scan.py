"""AST scan for host<->device crossing sites in a Taichi codebase.

Usage:
    python tools/hd_scan.py <dir> [<dir> ...]

e.g. ``python tools/hd_scan.py libs/tisolvers/src apps/tifft/src/tifft/Sim_managers``

Reports, per file, every site in PYTHON scope (i.e. outside @ti.kernel /
@ti.func bodies) that crosses the host-device boundary:

  to_numpy      x.to_numpy()                bulk device->host
  from_numpy    x.from_numpy(a)             bulk host->device
  fill          x.fill(v)                   kernel launch (cheap, listed for completeness)
  field_sub     f[...] read/write           per-element synced transfer (only for
                                            names/attrs assigned from ti.field/
                                            ti.*.field or placed via builder.place)
  kernel_ret    call of a @ti.kernel def    device->host scalar sync (only kernels
                                            whose body has `return <expr>`)
  ti_sync       ti.sync()                   explicit barrier

Kernel LAUNCH counting (host dispatch of void kernels) is intentionally not
listed per site — every kernel call is one — but the per-file launch-call
count is printed so hot files stand out.

The classification is static and per-module: a field constructed in one module
and subscripted in another is not attributed (rare in this codebase — fields
are subscripted where they are owned). Frequency (per-iteration vs per-stagger
vs build-time) still needs a human pass over the call sites; the scanner's job
is to make the inventory complete.

Test files (``tests/`` directories and ``test_*.py``) are skipped.
"""

import ast
import sys
from pathlib import Path


def is_ti_decorator(dec):
    # ti.kernel / ti.func / ti.real_func, possibly bare names after import
    s = ast.unparse(dec)
    return any(t in s for t in ("ti.kernel", "ti.func", "ti.real_func"))


def is_field_ctor(call: ast.Call) -> bool:
    f = call.func
    s = ast.unparse(f)
    return s.endswith(".field") or s == "ti.field"


class Registry(ast.NodeVisitor):
    """Collect (per module) names/attribute-paths assigned from field ctors,
    kernels-with-return, and kernel names."""

    def __init__(self):
        self.field_syms = set()  # 'self._rhs', 'phi0', ...
        self.kernels = set()  # bare + dotted method names
        self.kernels_ret = set()

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and is_field_ctor(node.value):
            for t in node.targets:
                self.field_syms.add(ast.unparse(t))
        self.generic_visit(node)

    def visit_Call(self, node):
        # builder.dense(...).place(a, b) / builder.place(...)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "place":
            for a in node.args:
                self.field_syms.add(ast.unparse(a))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if any(is_ti_decorator(d) for d in node.decorator_list):
            self.kernels.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and sub.value is not None:
                    self.kernels_ret.add(node.name)
                    break
        self.generic_visit(node)


class Scanner(ast.NodeVisitor):
    def __init__(self, reg: Registry, path: str):
        self.reg = reg
        self.path = path
        self.stack = []  # (name, is_device)
        self.hits = []  # (line, kind, snippet, enclosing)
        self.launches = 0

    # -- scope tracking ------------------------------------------------
    def _enter(self, node):
        dev = any(is_ti_decorator(d) for d in node.decorator_list)
        self.stack.append((node.name, dev))

    def in_device(self):
        return any(dev for _, dev in self.stack)

    def encl(self):
        return ".".join(n for n, _ in self.stack) or "<module>"

    def visit_FunctionDef(self, node):
        self._enter(node)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    # -- crossing sites ------------------------------------------------
    def _hit(self, node, kind, snippet):
        self.hits.append((node.lineno, kind, snippet[:88], self.encl()))

    def visit_Call(self, node):
        if not self.in_device():
            s = ast.unparse(node.func)
            if s.endswith(".to_numpy"):
                self._hit(node, "to_numpy", ast.unparse(node))
            elif s.endswith(".from_numpy"):
                self._hit(node, "from_numpy", ast.unparse(node))
            elif s.endswith(".fill"):
                self._hit(node, "fill", ast.unparse(node))
            elif s in ("ti.sync",):
                self._hit(node, "ti_sync", ast.unparse(node))
            else:
                tail = s.split(".")[-1]
                if tail in self.reg.kernels:
                    self.launches += 1
                    if tail in self.reg.kernels_ret:
                        self._hit(node, "kernel_ret", ast.unparse(node))
        self.generic_visit(node)

    def visit_Subscript(self, node):
        if not self.in_device():
            base = ast.unparse(node.value)
            if base in self.reg.field_syms:
                self._hit(node, "field_sub", ast.unparse(node))
        self.generic_visit(node)


def main(roots: list[str]) -> int:
    if not roots:
        print(__doc__)
        return 2
    files = []
    for r in roots:
        files += sorted(Path(r).rglob("*.py"))
    total = {}
    for f in files:
        if "/tests/" in str(f) or f.name.startswith("test_"):
            continue
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:
            continue
        reg = Registry()
        reg.visit(tree)
        sc = Scanner(reg, str(f))
        sc.visit(tree)
        if sc.hits:
            print(f"\n== {f} (python-scope kernel launch calls: {sc.launches})")
            for line, kind, snip, encl in sc.hits:
                print(f"  {line:5d} {kind:10s} [{encl}] {snip}")
                total[kind] = total.get(kind, 0) + 1
    print("\n== totals:", dict(sorted(total.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Static rules for generated device code, read with ``ast``; the file is never imported.

The check follows each function in execution order and tracks, where the text shows it,
whether a value is an integer or a real number and what shape it has. This finds the
mistakes a generator makes without any error from Taichi: constants computed in the
runtime's default precision, reals stored in an integer name, temporaries that were not
emitted, wrong indices, and results of the wrong number or shape. A value whose type cannot
be read is accepted.

It protects against mistakes, not against hostile code: an installed law is trusted.
"""

import ast
import re
from collections import Counter
from dataclasses import dataclass, replace

_OPS_MODULE = "ticonstit.user_law.ops"
_BUILTINS = frozenset({"range", "abs", "min", "max", "int", "len", "enumerate", "zip", "pow"})
# Results are real; integer arguments alone would be evaluated in the default precision.
_REAL_MATHS = frozenset(
    "sqrt rsqrt exp log sin cos tan asin acos atan2 tanh pow".split()  # noqa: SIM905
)
_SAME_TYPE_MATHS = frozenset({"abs", "min", "max", "select", "math.clamp"})
_ROUNDING = frozenset({"floor", "ceil", "round"})
_ZERO_ONE = {
    "Vector.zero": 1,
    "Vector.one": 1,
    "Matrix.zero": 2,
    "Matrix.one": 2,
    "Matrix.identity": 1,
}
# Every attribute of ``ti`` that device code may name.
ALLOWED_TI = (
    frozenset({"f64", "i32", "func", "data_oriented", "static", "cast", "ndrange"})
    | {"types.vector", "types.matrix", "Vector", "Matrix", "Matrix.rows", "Matrix.cols"}
    | {"math.isnan", "math.isinf"}
    | _REAL_MATHS
    | _SAME_TYPE_MATHS
    | _ROUNDING
    | set(_ZERO_ONE)
)
_COOKIE = re.compile(r"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")


@dataclass(frozen=True)
class DeviceProblem:
    line: int
    message: str


@dataclass(frozen=True)
class Value:
    """What the text shows of a value; None means unknown. ``number`` is a constant's value."""

    kind: str | None = None  # "int" or "real"
    shape: tuple | None = None
    number: float | None = None


UNKNOWN = Value()
_INT, _REAL = Value("int", ()), Value("real", ())


def _real(*shape):
    return Value("real", shape)


# Argument shapes and result of each function of ``ticonstit.user_law.ops``.
OPS = {
    "trace": ([(6,)], _REAL),
    "dev": ([(6,)], _real(6)),
    "ddot": ([(6,), (6,)], _REAL),
    "q_mises": ([(6,)], _REAL),
    "iso_stress": ([(6,), (2,)], _real(6)),
    "iso_tangent": ([(2,)], _real(6, 6)),
    "dev_projector": ([], _real(6, 6)),
    "dyad": ([(6,), (6,)], _real(6, 6)),
}


def interface(kind: str, n_row: int, n_state: int = 0, n: int = 0) -> dict:
    """``{method: (arguments, results)}`` a class of ``kind`` must define, as name to
    :class:`Value`. ``n_row``, ``n_state`` and ``n`` count parameters, state values and
    unknowns."""
    row = _real(n_row)
    if kind == "hardening/1":
        return {"radius": ({"p": _REAL, "row": row}, {"R": _REAL, "dR": _REAL})}
    step = {"sn": _real(6), "de": _real(6), "dt": _REAL}
    step |= {"s": _real(n_state), "el": _real(2), "row": row}
    solved = {"x": _real(n), **step}
    finish = {"sigma": _real(6), "s_new": _real(n_state), "delta_p": _REAL}
    finish |= {"d_eps_p": _real(6), "status": _INT}
    return {
        "trial": (step, {"sigma": _real(6), "active": _INT}),
        "guess": (step, {"x": _real(n)}),
        "bounds": (step, {"lo": _real(n), "hi": _real(n)}),
        "residual": (solved, {"r": _real(n)}),
        "jacobian": (solved, {"J": _real(n, n)}),
        "finish": (solved, finish),
        "tangent_parts": (
            solved,
            {"r_eps": _real(n, 6), "s_x": _real(6, n), "s_eps": _real(6, 6)},
        ),
    }


def _describe(shape) -> str:
    if shape == ():
        return "a scalar"
    if len(shape) == 1:
        return f"a vector of {shape[0]}"
    return f"a {'x'.join(map(str, shape))} matrix"


def _dotted(node) -> str | None:
    """``ti.types.vector`` for an attribute chain on a name, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


def _join(values) -> Value:
    """Common type of values that are combined element by element."""
    values = [v if isinstance(v, Value) else UNKNOWN for v in values]
    kinds = {v.kind for v in values}
    kind = "real" if "real" in kinds else ("int" if kinds == {"int"} else None)
    shapes = {v.shape for v in values} - {()}
    return Value(kind, () if not shapes else (shapes.pop() if len(shapes) == 1 else None))


def check_device_source(
    text: str,
    filename: str,
    licence: str,
    class_name: str,
    kind: str,
    *,
    n_row: int,
    n_state: int = 0,
    n_unknowns: int = 0,
    item_classes=(),
) -> list[DeviceProblem]:
    """All rule violations in the device file ``filename`` for one manifest item.

    ``item_classes`` names the classes of other items in the same file. ``n_row``,
    ``n_state`` and ``n_unknowns`` are the sizes the manifest declares.
    """
    lines = text.split("\n", 2)
    problems = set()
    expected = f"# SPDX-License-Identifier: {licence}"
    if lines[0] != expected:
        problems.add((1, f"first line must be {expected!r}, found {lines[0][:80]!r}"))
    for number, line in enumerate(lines[:2], 1):
        if _COOKIE.match(line):
            problems.add((number, "an encoding line is not allowed; the file is UTF-8"))
    try:
        tree = ast.parse(text, filename=filename)
        methods = interface(kind, n_row, n_state, n_unknowns)
        checker = _Checker(class_name, {class_name, *item_classes}, problems)
        checker.run(tree, kind, methods)
    except SyntaxError as exc:
        problems.add((exc.lineno or 1, f"syntax error: {exc.msg}"))
    except (RecursionError, MemoryError):
        problems.add((1, "an expression is nested too deeply to be read"))
    return [DeviceProblem(*p) for p in sorted(problems)]


class _Checker:
    def __init__(self, class_name, item_classes, problems):
        self.class_name = class_name
        self.item_classes = item_classes
        self.problems = problems
        self.ops_modules: set[str] = set()
        self.ops_functions: dict[str, str] = {}
        self.types: dict[str, Value] = {}
        self.integers: dict[str, Value] = {}
        self.functions: dict[str, ast.FunctionDef] = {}  # helpers, and methods as "self.name"
        self.attributes: dict[str, Value] = {}
        self.module_names: set[str] = set()
        self.stored: Counter = Counter()  # assignments per name in the current function
        self.results: dict = {}
        self.active: list[str] = []

    def add(self, node, message):
        self.problems.add((getattr(node, "lineno", 1), message))

    def run(self, tree, kind, methods):
        cls = self.module(tree)
        if cls is None:
            self.add(tree, f"class {self.class_name!r} named by the manifest is not defined")
        else:
            self.item_class(cls, kind, methods)
        for name, function in self.functions.items():
            method = name.removeprefix("self.")
            if name.startswith("self.") and method in methods:
                arguments, results = methods[method]
                got = self.call(name, list(arguments.values()), None)
                self.check_results(method, function, got, results)
            else:
                self.call(name, [UNKNOWN] * len(self.parameters(name)), None)

    # Module and class

    def bind(self, node, name):
        if name in self.module_names:
            self.add(node, f"{name!r} is defined twice at module level")
        self.module_names.add(name)

    def module(self, tree):
        found = None
        for i, node in enumerate(tree.body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports(node)
            elif isinstance(node, ast.ClassDef):
                self.bind(node, node.name)
                if node.name == self.class_name:
                    found = node
                elif node.name not in self.item_classes:
                    self.add(node, f"class {node.name!r} belongs to no item of the manifest")
            elif isinstance(node, ast.FunctionDef):
                self.bind(node, node.name)
                self.functions[node.name] = node
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                self.bind(node, node.targets[0].id)
                self.module_value(node.targets[0].id, node.value)
            elif not (i == 0 and _is_text(node)):
                self.add(node, "module level allows only imports, vector and matrix types, "
                         "integer constants, item classes and @ti.func helpers")  # fmt: skip
        return found

    def imports(self, node):
        for alias in node.names:
            if isinstance(node, ast.Import):
                name, bound = alias.name, alias.asname
                if name == "taichi" and bound == "ti":
                    self.bind(node, "ti")
                    continue
                if name == _OPS_MODULE and bound:
                    self.bind(node, bound)
                    self.ops_modules.add(bound)
                    continue
            else:
                module, bound = "." * node.level + (node.module or ""), alias.asname or alias.name
                if module == "__future__":
                    self.add(node, "'from __future__' is not allowed; Taichi reads annotations")
                    continue
                if (module, alias.name) == tuple(_OPS_MODULE.rsplit(".", 1)):
                    self.bind(node, bound)
                    self.ops_modules.add(bound)
                    continue
                if module == _OPS_MODULE and alias.name in OPS:
                    self.bind(node, bound)
                    self.ops_functions[bound] = alias.name
                    continue
                name = f"{module}.{alias.name}"
            written = name + (f" as {alias.asname}" if alias.asname else "")
            self.add(node, f"forbidden import {written!r}; only 'import taichi as ti' and "
                     f"the functions of {_OPS_MODULE} may be imported")  # fmt: skip

    def module_value(self, name, node):
        if isinstance(node, ast.Call) and _dotted(node.func) in (
            "ti.types.vector",
            "ti.types.matrix",
        ):
            self.types[name] = self.type_of(node)
            return
        value = self.integer_constant(node)
        if value is not None:
            self.integers[name] = value
            return
        self.integers[name] = UNKNOWN
        self.add(node, f"{name!r} is not an integer constant or a ti.types vector or matrix; "
                 "move a real constant into the method as ti.f64(...), Taichi cannot "
                 "evaluate it at import")  # fmt: skip

    def integer_constant(self, node) -> Value | None:
        kept, self.problems = self.problems, set()
        value = self.expr(node, {})
        clean, self.problems = not self.problems, kept
        ok = clean and isinstance(value, Value) and value.kind == "int"
        return value if ok and value.number is not None else None

    def item_class(self, cls, kind, methods):
        name = self.class_name
        if [_dotted(d) for d in cls.decorator_list] != ["ti.data_oriented"]:
            self.add(cls, f"class {name!r} must be decorated with @ti.data_oriented alone")
        if cls.bases or cls.keywords:
            self.add(cls, f"class {name!r} must not have base classes")
        init = None
        for i, node in enumerate(cls.body):
            if isinstance(node, ast.FunctionDef):
                if f"self.{node.name}" in self.functions or (init and node.name == "__init__"):
                    self.add(node, f"{name}.{node.name} is defined twice")
                if node.name == "__init__":
                    init = node
                else:
                    self.functions[f"self.{node.name}"] = node
            elif not (i == 0 and _is_text(node)):
                self.add(node, f"class {name!r} may hold only methods, no values")
        if init is not None:
            self.init_method(init)
        for method, (arguments, _) in methods.items():
            function = self.functions.get(f"self.{method}")
            if function is None:
                self.add(cls, f"{name}.{method} is missing; {kind} needs it")
                continue
            got = len(self.parameters(f"self.{method}"))
            if got != len(arguments):
                self.add(function, f"{name}.{method} takes {got} arguments after self, needs "
                         f"{len(arguments)}: {', '.join(arguments)}")  # fmt: skip

    def init_method(self, init):
        if ast.unparse(init.args) != "self" or init.decorator_list:
            self.add(init, f"{self.class_name}.__init__ must take only self, undecorated")
        for i, node in enumerate(init.body):
            if isinstance(node, ast.Pass) or (i == 0 and _is_text(node)):
                continue
            target = node.targets[0] if isinstance(node, ast.Assign) else None
            if target is not None and (_dotted(target) or "").count(".") == 1:
                value = self.integer_constant(node.value)
                if _dotted(target).startswith("self.") and value is not None:
                    self.attributes[target.attr] = value
                    continue
            self.add(node, f"{self.class_name}.__init__ may only set self.<name> to an integer "
                     "constant; real constants go into the methods as ti.f64(...)")  # fmt: skip

    # Functions

    def label(self, name):
        return name.replace("self.", f"{self.class_name}.")

    def parameters(self, name):
        arguments = [a.arg for a in self.functions[name].args.args]
        return arguments[1:] if name.startswith("self.") else arguments

    def call(self, name, values, node):
        """Follow a function for these argument types and return its result type."""
        function = self.functions[name]
        parameters = self.parameters(name)
        if len(values) != len(parameters):
            if node is not None:
                self.add(node, f"{name} takes {len(parameters)} arguments, got {len(values)}")
            values = [UNKNOWN] * len(parameters)
        if name in self.active:
            self.add(function, f"{self.label(name)} calls itself (recursion)")
            return UNKNOWN
        values = [replace(v, number=None) if isinstance(v, Value) else UNKNOWN for v in values]
        key = (name, *values)
        if key not in self.results:
            self.active.append(name)
            stored, self.stored = self.stored, _stores(function)
            self.results[key] = self.function(name, function, dict(zip(parameters, values)))
            self.stored = stored
            self.active.pop()
        return self.results[key]

    def function(self, name, function, env):
        label, arguments = self.label(name), function.args
        if [_dotted(d) for d in function.decorator_list] != ["ti.func"]:
            self.add(function, f"{label} must be decorated with @ti.func alone")
        if arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.posonlyargs:
            self.add(function, f"{label} may take only plain positional arguments")
        if arguments.defaults or arguments.kw_defaults:
            self.add(function, f"{label} must not have default arguments")
        if name.startswith("self.") and (not arguments.args or arguments.args[0].arg != "self"):
            self.add(function, f"{label} must take self first")
        for argument in arguments.args:
            if argument.annotation is not None:
                env[argument.arg] = self.type_of(argument.annotation)
        *body, last = function.body
        self.block(body, env)
        if isinstance(last, ast.Return) and last.value is not None:
            return self.expr(last.value, env)
        self.block([last], env)
        self.add(last, f"{label} must end with 'return' and its results")
        return UNKNOWN

    def check_results(self, method, function, got, expected):
        last = function.body[-1]
        if not isinstance(last, ast.Return) or last.value is None:
            return
        if got == UNKNOWN and isinstance(last.value, ast.Call):
            return
        values = got if isinstance(got, tuple) else (got,)
        label = f"{self.class_name}.{method}"
        if len(values) != len(expected):
            self.add(last, f"{label} returns {len(values)} values, needs {len(expected)}: "
                     f"{', '.join(expected)}")  # fmt: skip
            return
        for value, (name, need) in zip(values, expected.items()):
            if not isinstance(value, Value):
                self.add(last, f"{label}: {name} must be {_describe(need.shape)}, got a list")
            elif value.shape is not None and value.shape != need.shape:
                self.add(last, f"{label}: {name} is {_describe(value.shape)}, needs "
                         f"{_describe(need.shape)}")  # fmt: skip
            elif value.kind is not None and value.kind != need.kind:
                form = "f64, for example ti.f64(0.0)" if need.kind == "real" else "an i32 value"
                self.add(last, f"{label}: {name} must be {form}")

    # Statements

    def block(self, statements, env):
        for node in statements:
            if isinstance(node, ast.Assign):
                value = self.expr(node.value, env)
                for target in node.targets:
                    self.store(target, value, env)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                self.expr(node.value, env)
                self.store(node.target, self.type_of(node.annotation), env)
            elif isinstance(node, ast.AugAssign):
                current = self.expr(_as_load(node.target), env)
                value = self.expr(node.value, env)
                self.store(node.target, self.binary(node.op, current, value, node), env)
            elif isinstance(node, ast.If):
                self.expr(node.test, env)
                # Taichi keeps a name first set inside a block local to that block.
                self.block(node.body, dict(env))
                self.block(node.orelse, dict(env))
            elif isinstance(node, ast.For) and not node.orelse:
                inner = dict(env)
                self.loop_target(node.target, node.iter, env, inner)
                self.block(node.body, inner)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                self.expr(node.value, env)
            elif isinstance(node, ast.Return):
                self.add(node, "'return' inside a loop or branch, or before the last line")
            elif not (isinstance(node, ast.Pass) or _is_text(node)):
                word = _STATEMENT_WORDS.get(type(node).__name__, type(node).__name__.lower())
                self.add(node, f"{word!r} is not allowed in device code")

    def loop_target(self, target, iterable, env, inner) -> int | None:
        """Bind the loop names in ``inner``; returns the number of turns when it is constant."""
        if isinstance(iterable, ast.Call) and _dotted(iterable.func) == "ti.static":
            if len(iterable.args) == 1:
                iterable = iterable.args[0]
        turns, item = None, UNKNOWN
        called = _dotted(iterable.func) if isinstance(iterable, ast.Call) else None
        if called in ("range", "ti.ndrange"):
            limits = [self.expr(a, env) for a in iterable.args]
            numbers = [v.number if isinstance(v, Value) else None for v in limits]
            known = numbers and all(n is not None and abs(n) < 2**31 for n in numbers)
            if called == "range" and known and 0 not in numbers[2:]:
                turns = len(range(*map(int, numbers[:3])))
            item = _INT
        else:
            self.expr(iterable, env)
        for name in ast.walk(target):
            if isinstance(name, ast.Name):
                inner.pop(name.id, None)
                self.store(name, item, inner)
        return turns

    def store(self, target, value, env):
        if isinstance(target, (ast.Tuple, ast.List)):
            parts = value if isinstance(value, tuple) else (UNKNOWN,) * len(target.elts)
            if len(parts) != len(target.elts):
                self.add(target, f"{len(parts)} values are assigned to {len(target.elts)} names")
                parts = (UNKNOWN,) * len(target.elts)
            for element, part in zip(target.elts, parts):
                self.store(element, part, env)
        elif isinstance(target, ast.Name):
            name = target.id
            if name in self.module_names | _BUILTINS | {"self"}:
                self.add(target, f"{name!r} already names something else; use another local name")
            elif name in env:
                self.check_store(target, env[name], value)
            elif isinstance(value, Value) and self.stored[name] > 1:
                env[name] = replace(value, number=None)
            else:
                env[name] = value
        elif isinstance(target, ast.Subscript):
            self.check_store(target, self.expr(_as_load(target), env), value)
        else:
            self.add(target, f"assignment to {ast.unparse(target)!r} is not allowed")

    def check_store(self, target, old, new):
        if not (isinstance(old, Value) and isinstance(new, Value)):
            return
        name = ast.unparse(target)
        if old.kind == "int" and new.kind == "real":
            self.add(target, f"{name!r} starts as an integer, so this real value would be cut to "
                     "an integer; start it with ti.f64(...)")  # fmt: skip
        if None not in (old.shape, new.shape) and old.shape != new.shape:
            self.add(target, f"{name!r} is {_describe(old.shape)} and is set to "
                     f"{_describe(new.shape)}; use another name")  # fmt: skip

    # Types

    def dtype(self, node) -> str | None:
        kind = {"ti.f64": "real", "ti.i32": "int"}.get(_dotted(node))
        if kind is None:
            self.add(node, f"{ast.unparse(node)[:60]} is not allowed as a type; use ti.f64 "
                     "or ti.i32")  # fmt: skip
        return kind

    def type_of(self, node) -> Value:
        """The type named by an annotation or a module-level type definition."""
        if isinstance(node, ast.Name) and node.id in self.types:
            return self.types[node.id]
        if isinstance(node, ast.Call):
            rank = {"ti.types.vector": 1, "ti.types.matrix": 2}.get(_dotted(node.func))
            if rank and len(node.args) == rank + 1 and not node.keywords:
                sizes = [self.integer_constant(a) for a in node.args[:-1]]
                kind = self.dtype(node.args[-1])
                if None not in sizes:
                    return Value(kind, tuple(s.number for s in sizes))
            self.add(node, f"{ast.unparse(node)} is not allowed as a type; write "
                     "ti.types.vector(n, ti.f64) or ti.types.matrix(n, m, ti.f64) with "
                     "integer constants")  # fmt: skip
            return UNKNOWN
        return Value(self.dtype(node), ())

    # Expressions

    def expr(self, node, env):
        """Type of an expression: a :class:`Value`, or a tuple for a tuple or list."""
        method = getattr(self, f"on_{type(node).__name__}", None)
        if method is None:
            self.add(node, f"{ast.unparse(node)[:60]!r} is not allowed in device code")
            return UNKNOWN
        return method(node, env)

    def on_Constant(self, node, env):
        if isinstance(node.value, int):
            return Value("int", (), int(node.value))
        if isinstance(node.value, (float, complex)):
            self.add(node, f"bare floating constant {node.value!r}; write ti.f64({node.value!r})")
            return _REAL
        self.add(node, f"constant {node.value!r} is not allowed in device code")
        return UNKNOWN

    def on_Name(self, node, env):
        name = node.id
        if name in env:
            return env[name]
        if name in self.integers:
            return self.integers[name]
        if name == "float":
            self.add(node, "'float' is the default precision; use ti.f64")
        elif name in self.module_names | _BUILTINS | {"self"}:
            self.add(node, f"{name!r} is used as a value; it may only be called or followed by '.'")
        elif self.stored[name]:
            self.add(node, f"name {name!r} is used before it is assigned in this block")
        else:
            self.add(node, f"name {name!r} is used but never assigned (missing temporary)")
        env[name] = UNKNOWN  # one report per name
        return UNKNOWN

    def on_Tuple(self, node, env):
        return tuple(self.expr(e, env) for e in node.elts)

    on_List = on_Tuple

    def on_ListComp(self, node, env):
        inner, turns = dict(env), 1
        for generator in node.generators:
            count = self.loop_target(generator.target, generator.iter, inner, inner)
            for test in generator.ifs:
                self.expr(test, inner)
                count = None
            turns = None if None in (turns, count) else turns * count
        element = self.expr(node.elt, inner)
        return UNKNOWN if turns is None or turns > 1000 else (element,) * turns

    def on_NamedExpr(self, node, env):
        value = self.expr(node.value, env)
        self.store(node.target, value, env)
        return value

    def on_IfExp(self, node, env):
        self.expr(node.test, env)
        return _join([self.expr(node.body, env), self.expr(node.orelse, env)])

    def on_BoolOp(self, node, env):
        for value in node.values:
            self.expr(value, env)
        return _INT

    def on_Compare(self, node, env):
        for value in (node.left, *node.comparators):
            self.expr(value, env)
        return Value("int")

    def on_UnaryOp(self, node, env):
        value = self.expr(node.operand, env)
        if not isinstance(value, Value):
            return UNKNOWN
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return replace(value, kind="int", number=None)
        if isinstance(node.op, ast.USub) and value.number is not None:
            return replace(value, number=-value.number)
        return value

    def on_BinOp(self, node, env):
        left, right = self.expr(node.left, env), self.expr(node.right, env)
        return self.binary(node.op, left, right, node)

    def binary(self, op, left, right, node) -> Value:
        if not (isinstance(left, Value) and isinstance(right, Value)):
            return UNKNOWN
        a, b = left.number, right.number
        integers = left.kind == right.kind == "int"
        result = _join([left, right])
        if isinstance(op, ast.Pow):
            if integers and b is not None and b < 0:
                self.add(node, "a negative power of an integer is evaluated in the default "
                         "precision; write ti.f64(1.0) / ti.f64(...)")  # fmt: skip
                return replace(result, kind="real")
            if b in (2, 3, 4) and not (integers and a is not None):
                self.add(node, f"integer power {b!r} written with '**'; write a product")
        elif isinstance(op, ast.Div):
            if integers:
                self.add(node, "a quotient of integers is evaluated in the default precision; "
                         "write ti.f64(1.0) / ti.f64(3.0)")  # fmt: skip
            return replace(result, kind="real" if integers else result.kind)
        elif isinstance(op, ast.MatMult):
            shapes = (left.shape, right.shape)
            if None in shapes or () in shapes or shapes[0][-1] != shapes[1][0]:
                return replace(result, shape=None)
            return replace(result, shape=shapes[0][:-1] + shapes[1][1:])
        fold = _FOLD.get(type(op))
        if integers and fold and None not in (a, b) and max(abs(a), abs(b)) < 2**31:
            if not (isinstance(op, (ast.FloorDiv, ast.Mod)) and b == 0) and not (
                isinstance(op, ast.Pow) and b > 64
            ):
                return replace(result, number=fold(a, b))
        return result

    def on_Subscript(self, node, env):
        base = self.expr(node.value, env)
        parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        numbers = []
        for part in parts:
            if isinstance(part, ast.Slice):
                for bound in (part.lower, part.upper, part.step):
                    if bound is not None:
                        self.expr(bound, env)
                return UNKNOWN
            value = self.expr(part, env)
            numbers.append(value.number if isinstance(value, Value) else None)
        shape = (len(base),) if isinstance(base, tuple) else base.shape
        if shape is None or len(shape) != len(parts):
            return Value(_join(base).kind if isinstance(base, tuple) else base.kind)
        for number, size in zip(numbers, shape):
            if number is not None and not 0 <= number < size:
                written = ast.unparse(node)
                self.add(node, f"index {number} in {written!r} is outside; the size is {size}")
                return UNKNOWN
        if isinstance(base, tuple):
            return UNKNOWN if numbers[0] is None else base[numbers[0]]
        return Value(base.kind, ())

    def on_Attribute(self, node, env):
        dotted = _dotted(node) or ""
        root, _, rest = dotted.partition(".")
        if root == "ti":
            if self.allowed_ti(node, rest):
                self.add(node, f"{dotted!r} is used as a value; it may only be called")
            return UNKNOWN
        if root in self.ops_modules:
            self.add(node, f"{dotted!r} is used as a value; it may only be called")
            return UNKNOWN
        if root == "self" and "." not in rest:
            if rest in self.attributes:
                return self.attributes[rest]
            self.add(node, f"{dotted!r} is used as a value; it may only be called"
                     if dotted in self.functions else f"{dotted!r} does not exist")  # fmt: skip
            return UNKNOWN
        self.public(node)
        self.expr(node.value, env)
        return _INT if node.attr in ("n", "m") else UNKNOWN

    def public(self, node):
        if node.attr.startswith("_"):
            self.add(node, f"private name {ast.unparse(node)!r} is not allowed")

    def allowed_ti(self, node, name) -> bool:
        if name in ALLOWED_TI:
            return True
        hint = "use ti.f64, ti.i32, ti.static, ti.cast, ti.Vector, ti.Matrix, ti.math.clamp or "
        hint += "a basic maths function such as ti.sqrt"
        if name in ("f16", "f32"):
            hint = "real values are ti.f64"
        elif name in ("math.pi", "math.e"):
            hint = "write the number as ti.f64(...)"
        self.add(node, f"'ti.{name}' is not allowed in device code; {hint}")
        return False

    # Calls

    def on_Call(self, node, env):
        if any(isinstance(a, ast.Starred) for a in node.args):
            self.add(node, "'*' arguments are not allowed in device code")
            return UNKNOWN
        dotted = _dotted(node.func)
        root, _, rest = (dotted or "").partition(".")
        if root == "ti" and rest:
            return self.ti_call(node, rest, env)
        if dotted is not None and root not in env:
            if not rest and root in self.types:
                self.arguments(node, env)
                return self.types[root]
            if not rest and root in self.ops_functions:
                return self.ops_call(node, self.ops_functions[root], env)
            if rest and root in self.ops_modules:
                return self.ops_call(node, rest, env)
            if dotted in self.functions:
                return self.call(dotted, self.arguments(node, env, positional=True), node)
            if root == "self" and rest and "." not in rest:
                self.add(node, f"{dotted!r} does not exist")
                self.arguments(node, env)
                return UNKNOWN
            if not rest and root in _BUILTINS:
                return self.builtin_call(node, root, env)
        if isinstance(node.func, ast.Attribute):
            return self.value_method(node, env)
        if dotted == "float":
            self.add(node, "float() is the default precision; use ti.f64(...)")
        else:
            self.add(node, f"call of {ast.unparse(node.func)[:60]!r} is not allowed; call only "
                     "methods and @ti.func helpers of this file, its vector types, ti, ops "
                     f"and {', '.join(sorted(_BUILTINS))}")  # fmt: skip
        self.arguments(node, env)
        return UNKNOWN

    def arguments(self, node, env, positional=False):
        if positional and node.keywords:
            self.add(node, f"{ast.unparse(node.func)} takes its arguments by position")
        return [self.expr(a, env) for a in (*node.args, *(k.value for k in node.keywords))]

    def ops_call(self, node, name, env):
        values = self.arguments(node, env, positional=True)
        if name not in OPS:
            self.add(node, f"ops has no function {name!r}; it has {', '.join(OPS)}")
            return UNKNOWN
        shapes, result = OPS[name]
        if len(values) != len(shapes):
            self.add(node, f"ops.{name} takes {len(shapes)} arguments, got {len(values)}")
            return result
        for i, (value, shape) in enumerate(zip(values, shapes)):
            if isinstance(value, Value) and value.shape not in (None, shape):
                self.add(node, f"argument {i} of ops.{name} is {_describe(value.shape)}, needs "
                         f"{_describe(shape)}")  # fmt: skip
        return result

    def builtin_call(self, node, name, env):
        values = self.arguments(node, env, positional=True)
        if name == "pow" and len(values) == 2:
            return self.binary(ast.Pow(), *values, node)
        if name in ("abs", "min", "max"):
            return _join(values)
        return _INT if name in ("int", "len") else UNKNOWN

    def value_method(self, node, env):
        self.public(node.func)
        base = self.expr(node.func.value, env)
        base = base if isinstance(base, Value) else UNKNOWN
        name = node.func.attr
        if name == "cast" and len(node.args) == 1:
            return Value(self.dtype(node.args[0]), base.shape)
        self.arguments(node, env)
        if name == "transpose" and base.shape is not None:
            return Value(base.kind, base.shape[::-1])
        if name in ("dot", "norm", "norm_sqr", "trace", "determinant", "sum"):
            return Value(base.kind, ())
        return UNKNOWN

    def ti_call(self, node, name, env):
        if not self.allowed_ti(node, name):
            return UNKNOWN
        args = node.args
        if name in ("f64", "i32") and len(args) == 1 and not node.keywords:
            literal, sign = args[0], 1.0
            if isinstance(literal, ast.UnaryOp) and isinstance(literal.op, (ast.USub, ast.UAdd)):
                sign = -1.0 if isinstance(literal.op, ast.USub) else 1.0
                literal = literal.operand
            if name == "f64" and isinstance(literal, ast.Constant):
                if type(literal.value) is float:
                    return Value("real", (), sign * literal.value)
            value = self.expr(args[0], env)
            shape = value.shape if isinstance(value, Value) else None
            return Value("real" if name == "f64" else "int", shape)
        if name == "cast" and args:
            value = self.expr(args[0], env)
            given = args[1] if len(args) > 1 else next((k.value for k in node.keywords), None)
            shape = value.shape if isinstance(value, Value) else None
            if given is None:
                self.add(node, "ti.cast needs a type: ti.f64 or ti.i32")
                return Value(None, shape)
            return Value(self.dtype(given), shape)
        if name == "static" and len(args) == 1:
            return self.expr(args[0], env)
        if name in _ZERO_ONE and args:
            sizes = [self.expr(a, env) for a in args[1:]]
            shape = tuple(s.number if isinstance(s, Value) else None for s in sizes)
            shape = shape * 2 if name == "Matrix.identity" else shape
            ok = len(sizes) == _ZERO_ONE[name] and None not in shape
            return Value(self.dtype(args[0]), shape if ok else None)
        if name in ("Vector", "Matrix") or name in _ROUNDING:
            given = args[1:] + [k.value for k in node.keywords if k.arg in ("dt", "dtype")]
            kinds = [self.dtype(g) for g in given]
            value = self.expr(args[0], env) if args else UNKNOWN
            if isinstance(value, tuple):
                rows = [v for v in value if isinstance(v, tuple)]
                entries = [e for r in rows for e in r] if rows else value
                shape = (len(value), len(rows[0])) if rows else (len(value),)
                value = Value(_join(entries).kind, shape)
            return replace(value, kind=kinds[0], number=None) if kinds else value
        values = self.arguments(node, env)
        if name in _REAL_MATHS:
            result = _join(values)
            if result.kind == "int":
                self.add(node, f"ti.{name} of integers is evaluated in the default precision; "
                         "write the argument as ti.f64(...)")  # fmt: skip
            return replace(result, kind="real" if result.kind == "int" else result.kind)
        if name in _SAME_TYPE_MATHS:
            return _join(values[1:] if name == "select" else values)
        if name in ("math.isnan", "math.isinf"):
            return Value("int")
        if name in ("Matrix.rows", "Matrix.cols"):
            return UNKNOWN
        self.add(node, f"{ast.unparse(node)[:60]!r} is not allowed here")
        return UNKNOWN


_FOLD = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}
_STATEMENT_WORDS = {
    "FunctionDef": "nested function",
    "ClassDef": "nested class",
    "Import": "import inside a function",
    "ImportFrom": "import inside a function",
    "For": "for ... else",
    "AnnAssign": "annotation without a value",
    "Expr": "expression without effect",
    "Delete": "del",
}


def _is_text(node) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _as_load(target):
    """A copy of an assignment target that reads it."""
    fields = {name: getattr(target, name) for name in target._fields if name != "ctx"}
    return ast.copy_location(type(target)(**fields, ctx=ast.Load()), target)


def _stores(function) -> Counter:
    return Counter(
        n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )

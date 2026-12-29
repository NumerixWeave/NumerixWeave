"""JSON schemas of ``numerixweave-target/1`` and a validator for them without ``jsonschema``.

The schema files in ``schemas/`` are the published form (JSON Schema draft 2020-12). This
module reads the same files and interprets the subset of keywords they use, so that the
check needs only the standard library. A keyword outside that subset raises
``SchemaKeywordError`` instead of being ignored, which keeps the two readings from drifting
apart silently.

Every problem in a document is reported, not only the first one.
"""

import json
import math
import re
from dataclasses import dataclass
from functools import cache
from importlib import resources

SCHEMA_FILES = {
    "manifest": "manifest.schema.json",
    "element_table": "element_table.schema.json",
    "reference/hardening/1": "reference_hardening.schema.json",
    "reference/local_residual/1": "reference_local_residual.schema.json",
}

# Keywords that carry no constraint.
_ANNOTATIONS = frozenset({"$schema", "$id", "$defs", "$comment", "title", "description"})
_CONSTRAINTS = frozenset(
    {
        "$ref",
        "type",
        "enum",
        "const",
        "properties",
        "required",
        "additionalProperties",
        "propertyNames",
        "minProperties",
        "items",
        "minItems",
        "maxItems",
        "pattern",
        "minLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "allOf",
        "if",
        "then",
        "else",
    }
)


class SchemaKeywordError(RuntimeError):
    """A schema uses a keyword this validator does not interpret."""


class DocumentError(ValueError):
    """A file is not strict JSON: a parse error, a duplicate key, NaN, Infinity, or nesting
    or digits beyond what can be read."""


@dataclass(frozen=True)
class SchemaError:
    """One violation. ``path`` leads from the document root to the offending value."""

    path: tuple
    message: str

    def location(self) -> str:
        return format_path(self.path)


def format_path(path) -> str:
    """``("items", 0, "parameters", 2, "units")`` -> ``items[0].parameters[2].units``. A key
    that is not an identifier is quoted: ``sha256['spec/swift.yaml']``."""
    text = ""
    for part in path:
        if isinstance(part, int) or not part.isidentifier():
            text += f"[{part!r:.80}]"
        else:
            text += f".{part}" if text else str(part)
    return text or "(document)"


def _reject_constant(name):
    raise DocumentError(f"{name} is not a JSON number")


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise DocumentError(f"duplicate key {key!r:.80}")
        out[key] = value
    return out


def loads_strict(text: str):
    """Parse JSON, refusing NaN, Infinity and duplicate keys, which ``json.loads`` accepts."""
    try:
        return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)
    except json.JSONDecodeError as exc:
        raise DocumentError(f"not valid JSON: {exc}") from None
    except RecursionError:
        raise DocumentError("nested too deeply") from None
    except DocumentError:
        raise
    except ValueError:  # Python refuses to convert integers of thousands of digits
        raise DocumentError("an integer has too many digits") from None


@cache
def load_schema(name: str) -> dict:
    """The schema called ``name`` in ``SCHEMA_FILES``, read from the installed package."""
    text = resources.files(__package__).joinpath("schemas", SCHEMA_FILES[name]).read_text("utf-8")
    schema = loads_strict(text)
    _check_keywords(schema)
    return schema


def _check_keywords(schema):
    if isinstance(schema, bool):
        return
    unknown = set(schema) - _ANNOTATIONS - _CONSTRAINTS
    if unknown:
        raise SchemaKeywordError(f"unsupported schema keywords: {sorted(unknown)}")
    for key in ("properties", "$defs"):
        for sub in schema.get(key, {}).values():
            _check_keywords(sub)
    for key in ("additionalProperties", "propertyNames", "items", "if", "then", "else"):
        if key in schema:
            _check_keywords(schema[key])
    for sub in schema.get("allOf", []):
        _check_keywords(sub)


def json_type(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _is_type(value, name: str) -> bool:
    actual = json_type(value)
    if name == "integer":
        return actual == "number" and (isinstance(value, int) or float(value).is_integer())
    return actual == name


def _json_equal(a, b) -> bool:
    ta, tb = json_type(a), json_type(b)
    if ta != tb:
        return False
    if ta == "array":
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if ta == "object":
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b


def _show(value) -> str:
    kind = json_type(value)
    if kind in ("array", "object"):
        return f"of type {kind}"
    text = json.dumps(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _fits_f64(value) -> bool:
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def validate(document, schema_name: str) -> list[SchemaError]:
    """All violations of the named schema in ``document``; an empty list when it conforms.

    Beyond the schema, a number that f64 cannot hold is refused: ``json.loads`` turns
    ``1e999`` into infinity. As in JSON Schema, ``3.0`` is an integer."""
    root = load_schema(schema_name)
    errors: list[SchemaError] = []
    _validate(document, root, root, (), errors)
    return errors


def _resolve(root: dict, ref: str) -> dict:
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise SchemaKeywordError(f"only local references are supported, got {ref!r}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _validate(value, schema, root, path, errors):
    if schema is True:
        return
    if schema is False:
        errors.append(SchemaError(path, "no value is allowed here"))
        return

    if "$ref" in schema:
        _validate(value, _resolve(root, schema["$ref"]), root, path, errors)

    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(value, n) for n in names):
            errors.append(
                SchemaError(path, f"expected {' or '.join(names)}, got {json_type(value)}")
            )
            return
        if json_type(value) == "number" and not _fits_f64(value):
            errors.append(SchemaError(path, "the number is outside the range of f64"))
            return

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(
            SchemaError(path, f"unknown value {_show(value)}; expected {_show(schema['const'])}")
        )
    if "enum" in schema and not any(_json_equal(value, e) for e in schema["enum"]):
        allowed = ", ".join(_show(e) for e in schema["enum"])
        errors.append(SchemaError(path, f"unknown value {_show(value)}; allowed: {allowed}"))

    kind = json_type(value)
    if kind == "object":
        _validate_object(value, schema, root, path, errors)
    elif kind == "array":
        _validate_array(value, schema, root, path, errors)
    elif kind == "string":
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(SchemaError(path, "empty text" if value == "" else "text too short"))
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            errors.append(SchemaError(path, _wrong_form(value, schema)))
    elif kind == "number":
        _validate_number(value, schema, path, errors)

    for sub in schema.get("allOf", []):
        _validate(value, sub, root, path, errors)

    if "if" in schema:
        probe: list[SchemaError] = []
        _validate(value, schema["if"], root, path, probe)
        branch = "then" if not probe else "else"
        if branch in schema:
            _validate(value, schema[branch], root, path, errors)


def _wrong_form(value, schema) -> str:
    return f"{_show(value)} has the wrong form; expected {schema['description']}"


def _validate_object(value, schema, root, path, errors):
    for key in schema.get("required", []):
        if key not in value:
            errors.append(SchemaError((*path, key), "missing"))
    if "minProperties" in schema and len(value) < schema["minProperties"]:
        errors.append(SchemaError(path, f"needs at least {schema['minProperties']} entries"))
    properties = schema.get("properties", {})
    for key, item in value.items():
        if "propertyNames" in schema:
            probe: list[SchemaError] = []
            _validate(key, schema["propertyNames"], root, path, probe)
            if probe:
                errors.append(SchemaError((*path, key), f"key {probe[0].message}"))
        if key in properties:
            _validate(item, properties[key], root, (*path, key), errors)
        elif "additionalProperties" in schema:
            extra = schema["additionalProperties"]
            if extra is False:
                errors.append(SchemaError((*path, key), "unknown key"))
            else:
                _validate(item, extra, root, (*path, key), errors)


def _validate_array(value, schema, root, path, errors):
    if "minItems" in schema and len(value) < schema["minItems"]:
        errors.append(
            SchemaError(path, f"has {len(value)} entries, needs at least {schema['minItems']}")
        )
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        errors.append(
            SchemaError(path, f"has {len(value)} entries, allows at most {schema['maxItems']}")
        )
    if "items" in schema:
        for i, item in enumerate(value):
            _validate(item, schema["items"], root, (*path, i), errors)


def _validate_number(value, schema, path, errors):
    if "minimum" in schema and value < schema["minimum"]:
        errors.append(SchemaError(path, f"{_show(value)} is below {schema['minimum']}"))
    if "maximum" in schema and value > schema["maximum"]:
        errors.append(SchemaError(path, f"{_show(value)} is above {schema['maximum']}"))
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        errors.append(
            SchemaError(path, f"{_show(value)} must be above {schema['exclusiveMinimum']}")
        )
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        errors.append(
            SchemaError(path, f"{_show(value)} must be below {schema['exclusiveMaximum']}")
        )

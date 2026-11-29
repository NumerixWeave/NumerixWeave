"""The authoritative hardening-law YAML sources under ``laws/plasticity`` satisfy their kind schema."""

import itertools
from pathlib import Path

import pytest
import yaml

# Law file -> expected schema kind.
LAW_KINDS = {
    "swift_voce.yaml": "isotropic",
    "johnson_cook.yaml": "isotropic",
    "zerilli_armstrong.yaml": "isotropic",
    "tabulated_isotropic.yaml": "tabulated",
    "armstrong_frederick.yaml": "kinematic",
    "chaboche.yaml": "kinematic",
}

_VALID_KINDS = {"isotropic", "kinematic", "tabulated"}


def _laws_plasticity_dir() -> Path:
    """Locate ``laws/plasticity/`` by walking up from this test file.

    Returns the first ancestor directory that contains ``laws/plasticity/``.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "laws" / "plasticity"
        if candidate.is_dir():
            return candidate
    raise AssertionError(f"could not locate laws/plasticity/ walking up from {here}")


def _load(filename: str) -> dict:
    path = _laws_plasticity_dir() / filename
    assert path.is_file(), f"missing law YAML: {path}"
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert isinstance(doc, dict), f"{filename}: top level must be a mapping"
    return doc


def _validate_common(doc: dict, filename: str) -> None:
    """Keys every law kind must carry: a non-empty ``name`` and a valid ``kind``."""
    assert "name" in doc, f"{filename}: missing required 'name'"
    assert isinstance(doc["name"], str) and doc["name"], (
        f"{filename}: 'name' must be a non-empty string"
    )
    assert "kind" in doc, f"{filename}: missing required 'kind'"
    assert doc["kind"] in _VALID_KINDS, f"{filename}: 'kind' {doc['kind']!r} not in {_VALID_KINDS}"
    # Optional parameter bounds: a list of non-empty strings such as "m_JC > 0".
    constraints = doc.get("constraints", [])
    assert isinstance(constraints, list), f"{filename}: 'constraints' must be a list"
    for item in constraints:
        assert isinstance(item, str) and item.strip(), (
            f"{filename}: each constraint must be a non-empty string, got {item!r}"
        )


def _validate_isotropic(doc: dict, filename: str) -> None:
    """Isotropic: parameters + variables + expressions with R/H/Q roles."""
    for key in ("parameters", "variables", "expressions"):
        assert key in doc, f"{filename}: isotropic law missing '{key}'"
    assert isinstance(doc["parameters"], list), f"{filename}: 'parameters' must be a list"
    assert doc["variables"] == ["p", "edot", "T"], (
        f"{filename}: 'variables' must be [p, edot, T], got {doc['variables']!r}"
    )
    expr = doc["expressions"]
    assert isinstance(expr, dict), f"{filename}: 'expressions' must be a mapping"
    for role in ("R", "H", "Q"):
        assert role in expr, f"{filename}: expressions missing role '{role}'"
        assert isinstance(expr[role], str) and expr[role].strip(), (
            f"{filename}: expression '{role}' must be a non-empty string"
        )


def _validate_kinematic(doc: dict, filename: str) -> None:
    """Kinematic: a ``kinematic`` backstress section + an isotropic yield radius."""
    assert "kinematic" in doc, f"{filename}: kinematic law missing 'kinematic' section"
    kin = doc["kinematic"]
    assert isinstance(kin, dict), f"{filename}: 'kinematic' must be a mapping"
    for key in ("n_back", "backstress_parameters", "X", "dX", "dX_increment"):
        assert key in kin, f"{filename}: kinematic section missing '{key}'"
    # The three backstress expressions must be non-empty strings, not just
    # key-present: X(p) (closed form), dX = dX/dp, dX_increment (incremental ODE).
    for role in ("X", "dX", "dX_increment"):
        assert isinstance(kin[role], str) and kin[role].strip(), (
            f"{filename}: kinematic '{role}' must be a non-empty string"
        )
    assert isinstance(kin["backstress_parameters"], list), (
        f"{filename}: 'backstress_parameters' must be a list"
    )
    assert kin["n_back"] == len(kin["backstress_parameters"]), (
        f"{filename}: n_back ({kin['n_back']}) != len(backstress_parameters) "
        f"({len(kin['backstress_parameters'])})"
    )
    assert "yield_radius" in doc, f"{filename}: kinematic law missing 'yield_radius'"


def _validate_tabulated(doc: dict, filename: str) -> None:
    """Tabulated: a ``table`` block with columns / interpolation / data."""
    assert "table" in doc, f"{filename}: tabulated law missing 'table' block"
    table = doc["table"]
    assert isinstance(table, dict), f"{filename}: 'table' must be a mapping"
    assert table.get("columns") == ["p", "sigma_y"], (
        f"{filename}: table.columns must be [p, sigma_y], got {table.get('columns')!r}"
    )
    assert table.get("interpolation") == "linear", (
        f"{filename}: table.interpolation must be 'linear'"
    )
    data = table.get("data")
    assert isinstance(data, list) and len(data) >= 2, (
        f"{filename}: table.data must be a list with >= 2 rows"
    )
    for row in data:
        assert isinstance(row, list) and len(row) == 2, (
            f"{filename}: each table.data row must be [p, sigma_y]"
        )
    # The YAML header claims "p strictly increasing"; assert the p column (first
    # entry of each row) is at least monotone non-decreasing so the piecewise-
    # linear interpolant is well-defined (no back-tracking / duplicate abscissa
    # regressions slipping past).
    p_col = [row[0] for row in data]
    assert all(p_lo <= p_hi for p_lo, p_hi in itertools.pairwise(p_col)), (
        f"{filename}: table.data 'p' column must be monotone non-decreasing, got {p_col!r}"
    )


_VALIDATORS = {
    "isotropic": _validate_isotropic,
    "kinematic": _validate_kinematic,
    "tabulated": _validate_tabulated,
}


class TestLawYamlSchema:
    @pytest.mark.parametrize(
        ("filename", "kind"),
        list(LAW_KINDS.items()),
        ids=list(LAW_KINDS.keys()),
    )
    def test_yaml_parses_and_matches_kind_schema(self, filename: str, kind: str):
        """Each YAML parses and satisfies the LOCAL structural schema for its kind."""
        doc = _load(filename)
        _validate_common(doc, filename)
        assert doc["kind"] == kind, f"{filename}: expected kind {kind!r}, got {doc['kind']!r}"
        _VALIDATORS[kind](doc, filename)

    def test_chaboche_yaml_n_back_gte_2(self):
        """Chaboche has >= 2 backstresses."""
        doc = _load("chaboche.yaml")
        kin = doc["kinematic"]
        assert kin["n_back"] >= 2, f"Chaboche n_back must be >= 2, got {kin['n_back']}"
        assert len(kin["backstress_parameters"]) >= 2, (
            "Chaboche backstress_parameters must list >= 2 components, got "
            f"{len(kin['backstress_parameters'])}"
        )

    def test_zerilli_armstrong_variants_bcc_fcc(self):
        """Zerilli-Armstrong carries both BCC and FCC lattice variants."""
        doc = _load("zerilli_armstrong.yaml")
        assert "variants" in doc, "zerilli_armstrong.yaml: missing 'variants' block"
        variants = doc["variants"]
        assert isinstance(variants, dict), "zerilli_armstrong.yaml: 'variants' must be a mapping"
        for lattice in ("BCC", "FCC"):
            assert lattice in variants, (
                f"zerilli_armstrong.yaml: variants missing '{lattice}' branch"
            )
            branch = variants[lattice]
            assert isinstance(branch, dict), (
                f"zerilli_armstrong.yaml: variants.{lattice} must be a mapping"
            )
            assert "R" in branch, (
                f"zerilli_armstrong.yaml: variants.{lattice} missing 'R' expression"
            )
            assert isinstance(branch["R"], str) and branch["R"].strip(), (
                f"zerilli_armstrong.yaml: variants.{lattice}.R must be a non-empty string"
            )

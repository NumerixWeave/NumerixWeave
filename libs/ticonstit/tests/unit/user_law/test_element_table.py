"""``ElementTable``: an ``element/1`` table read, rebuilt from its basis and checked, from a
file and from an installed package; and the refusals, each naming its key."""

import json
import shutil

import numpy as np
import pytest
from _helpers import law_packages as lp

from ticonstit.user_law import packages
from ticonstit.user_law.element_table import ElementTable, ElementTableError
from ticonstit.user_law.packages import LawPackageError

ROOT = lp.root_of(lp.ELEMENT_PROJECT)
HEX8 = ROOT / "elements" / "hex8_table.json"
WEDGE6 = ROOT / "elements" / "wedge6.json"


@pytest.fixture
def site(tmp_path, monkeypatch):
    folder = tmp_path / "site"
    folder.mkdir()
    lp.use_site(monkeypatch, folder)
    yield folder
    packages.refresh()


def _changed(path, change) -> bytes:
    document = json.loads(path.read_text("utf-8"))
    change(document)
    return json.dumps(document).encode()


def test_the_hex8_table_is_read_with_its_rules_faces_and_orders():
    table = ElementTable.from_file(HEX8)
    assert (table.name, table.cell, table.n_nodes) == ("hex8_table", "hex", 8)
    assert table.stiffness.size == table.mass.size == 8
    assert table.stiffness.N.shape == (8, 8) and table.stiffness.dN.shape == (8, 8, 3)
    assert np.sum(table.stiffness.weights) == pytest.approx(8.0, rel=1e-15)
    assert len(table.faces) == 6 and all(kind == "quad4" for kind, _ in table.faces)
    assert len(table.edges) == 12
    assert table.vtk == (12, tuple(range(8)))
    assert table.abaqus == ("C3D8", tuple(range(8)))
    assert table.provenance is None


@pytest.mark.parametrize("path", [HEX8, WEDGE6], ids=["hex8", "wedge6"])
def test_listed_values_equal_the_basis_at_every_point(path):
    table = ElementTable.from_file(path)
    for rule in (table.stiffness, table.mass):
        N, dN = table.shape_functions(rule.points)
        np.testing.assert_allclose(rule.N, N, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(rule.dN, dN, rtol=0.0, atol=1e-12)
        # the shape functions sum to one and their gradients to zero
        np.testing.assert_allclose(N.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(dN.sum(axis=1), 0.0, rtol=0.0, atol=1e-14)
    # each shape function is one at its own node and zero at the others
    N, _ = table.shape_functions(table.node_coords)
    np.testing.assert_allclose(N, np.eye(table.n_nodes), rtol=0.0, atol=1e-14)
    coefficients = table.coefficients
    assert coefficients.shape == (table.n_nodes, table.n_nodes)


def test_the_identity_holds_the_hash_of_the_table_bytes():
    import hashlib

    table = ElementTable.from_file(HEX8)
    identity = table.identity()
    assert identity["table_sha256"] == hashlib.sha256(HEX8.read_bytes()).hexdigest()
    assert (identity["nodes"], identity["stiffness_points"], identity["mass_points"]) == (8, 8, 8)
    json.dumps(identity)  # plain values


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda d: d["rules"]["stiffness"]["dN"][3][2].__setitem__(1, 0.5),
         "table.rules.stiffness.dN: dN[3][2][1] = 0.5 differs from the basis value"),
        (lambda d: d.pop("edges"), "table.edges: missing"),
        (lambda d: d.__setitem__("colour", 1), "table.colour: unknown key"),
        (lambda d: d["basis"].__setitem__(7, [2, 0, 0]),
         "table.basis: is not the basis of the 8-node hex"),
    ],
    ids=["wrong_gradient", "missing_key", "unknown_key", "wrong_basis"],
)  # fmt: skip
def test_a_table_that_fails_the_check_is_refused_by_key(change, expected):
    with pytest.raises(ElementTableError) as info:
        ElementTable.from_bytes(_changed(HEX8, change), name="bad")
    assert info.value.subject == "Element 'bad'"
    assert any(error.startswith(expected) for error in info.value.errors), info.value.errors


def test_a_mass_rule_whose_listed_zeros_hide_massless_nodes_is_refused():
    # Two opposite corners, weight 4 each: exact for degree one. The basis gives N = 0 at
    # six nodes there; listed as 1e-16 they would give each of them a tiny positive mass.
    def change(document):
        points = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
        N, dN = ElementTable.from_file(HEX8).shape_functions(points)
        assert np.count_nonzero(N == 0.0) == 14
        document["rules"]["mass"] = {
            "points": points.tolist(), "weights": [4.0, 4.0], "exact_degree": 1,
            "N": np.where(N == 0.0, 1e-16, N).tolist(), "dN": dN.tolist(),
        }  # fmt: skip

    with pytest.raises(ElementTableError) as info:
        ElementTable.from_bytes(_changed(HEX8, change), name="bad")
    assert list(info.value.errors) == [
        "table.rules.mass: lumped mass (HRZ) of node 1 is not positive"
    ]


def test_unreadable_bytes_are_refused():
    with pytest.raises(ElementTableError, match="table: "):
        ElementTable.from_bytes(b"{not json", name="bad")
    with pytest.raises(ElementTableError, match="table: "):
        ElementTable.from_bytes(b"\xff\xfe", name="bad")


# Installed elements


def test_an_installed_element_is_found_checked_and_kept(site):
    lp.install_wheel(site, lp.ELEMENT_PROJECT)
    table = packages.installed_element("hex8_table")
    assert isinstance(table, ElementTable) and table.version == "1"
    assert packages.installed_element("hex8_table") is table
    origin = table.provenance
    assert (origin.distribution, origin.distribution_version) == ("nw-example-elements", "0.1.0")
    assert (origin.kind, origin.item, origin.licence) == ("element/1", "hex8_table", "MIT")
    assert set(origin.files) == {"nw_target.json", "elements/hex8_table.json",
                                 "spec/hex8_table.yaml"}  # fmt: skip
    assert origin.files["elements/hex8_table.json"] == table.sha256
    assert packages.installed_element("no_such_element") is None
    assert packages.installed_element_names() == ["hex8_table", "wedge6"]


def test_a_kept_table_cannot_be_changed_in_place(site):
    lp.install_wheel(site, lp.ELEMENT_PROJECT)
    table = packages.installed_element("hex8_table")
    arrays = [table.node_coords]
    for rule in (table.stiffness, table.mass):
        arrays += [rule.points, rule.weights, rule.N, rule.dN]
    for array in arrays:
        with pytest.raises(ValueError, match="read-only"):
            array[0] *= 2.0
    with pytest.raises(TypeError):
        table.provenance.files["elements/hex8_table.json"] = "0" * 64
    again = packages.installed_element("hex8_table")
    assert again is table and float(np.sum(again.stiffness.weights)) == pytest.approx(8.0)
    assert table.identity()["provenance"]["files"] == dict(table.provenance.files)


def test_a_changed_table_file_is_refused_by_its_hash(site):
    target = lp.install_wheel(site, lp.ELEMENT_PROJECT)
    path = target / "elements" / "hex8_table.json"
    path.write_bytes(_changed(path, lambda d: None))
    with pytest.raises(LawPackageError) as info:
        packages.installed_element("hex8_table")
    assert info.value.subject == "Element 'hex8_table' of nw-example-elements 0.1.0"
    assert "sha256: file 'elements/hex8_table.json' has sha256" in str(info.value)
    # the other element of the package is not affected
    assert isinstance(packages.installed_element("wedge6"), ElementTable)
    assert packages.installed_element_names() == ["wedge6"]


def test_a_wrong_gradient_with_a_fresh_hash_is_refused(site, tmp_path):
    project = tmp_path / "elements"
    shutil.copytree(lp.ELEMENT_PROJECT, project)
    path = lp.root_of(project) / "elements" / "hex8_table.json"
    path.write_bytes(_changed(path, lambda d: d["rules"]["mass"]["dN"][0][0].__setitem__(0, 0.0)))
    lp.edit_manifest(lp.root_of(project), lambda m: None)
    lp.install_wheel(site, project)
    with pytest.raises(LawPackageError, match=r"table\.rules\.mass\.dN: dN\[0\]\[0\]\[0\]"):
        packages.installed_element("hex8_table")


def test_a_reserved_element_name_is_refused(site, tmp_path):
    project = tmp_path / "elements"
    shutil.copytree(lp.ELEMENT_PROJECT, project)
    lp.install_wheel(
        site, project, entry_points="[numerixweave.elements]\nHEX8 = nw_example_elements"
    )
    with pytest.raises(LawPackageError, match="the name hex8 belongs to NumerixWeave"):
        packages.installed_element("HEX8")

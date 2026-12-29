"""The capability tools on a mesh of 6-node wedges.

* the case check: a clean wedge case with a pressure on a face set and on a node set has no
  remarks; a node set whose faces are ambiguous is a finding at the load;
* the mesh inspection of a wedge file: element count, node sets, no remarks;
* the run summary: wedge volumes and volume averages of written fields, on a distorted mesh
  against an independent integration, and of a finished quasi-static run with VTU output.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from _helpers import wedge_mesh as wm
from _helpers.law_package import install_elements

from nw_capabilities.contracts import DocumentSource, OperationRequest, SourceFormat
from tifem.capabilities.documents import parse_document
from tifem.capabilities.operations import MESH_INSPECT_OPERATION_ID, invoke_tifem_operation
from tifem.capabilities.results import summarize_run
from tifem.capabilities.runs import prepare_tifem_run
from tiprpo.post import FastDumpManager

#: The two orders VTK has given its wedge, by Abaqus positions: before VTK 9.7 the first
#: triangle runs clockwise seen from the second, from VTK 9.7 counter-clockwise as in Abaqus.
#: The summary must give the same volumes for both.
VTK_ORDERS = {"VTK before 9.7": [0, 2, 1, 3, 5, 4], "VTK 9.7": [0, 1, 2, 3, 4, 5]}
N = (3, 2, 2)


def _wedge_mesh(folder, *, perturb=0.2, seed=4):
    """A distorted brick of wedges with flat sides, its face set ``top`` (triangles at
    ``z = 1``) and the node sets of its six sides."""
    nodes, wedges, labels = wm.wedge_grid(*N, perturb=perturb, seed=seed)
    for k in range(3):  # the sides stay flat
        side = (labels[:, k] == 0) | (labels[:, k] == N[k])
        nodes[side, k] = labels[side, k] / N[k]
    top = [[int(a) for a in wedge[3:]] for wedge in wedges if (labels[wedge[3:], 2] == N[2]).all()]
    sides = {
        f"{axis}{end}": np.flatnonzero(labels[:, k] == (0 if end == 0 else N[k]))
        for k, axis in enumerate("xyz")
        for end in (0, 1)
    }
    path = wm.write_inp(folder / "wedges.inp", nodes, wedges, nsets=sides, surfaces={"top": top})
    return path, nodes, wedges, labels


def _case(loads):
    return {
        "name": "wedge_case",
        "allow_experimental": True,
        "mesh": {"file": "wedges.inp", "element_type": "wedge6", "table_element": "wedge6"},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Law",
                "Physical": {"rho": 7850.0},
                "Elastic": {"E": 200.0e9, "nu": 0.3},
                "Law": {
                    "name": "Chaboche",
                    "params": {
                        "sigma0": 1.0e15,
                        "Q": 100.0e6,
                        "b": 10.0,
                        "backstress": [{"C": 60.0e9, "gamma": 600.0}],
                    },
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": f"{axis}0", "components": [axis], "value": 0.0}
                for axis in "xyz"
            ],
            "loads": loads,
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.5, "n_steps": 2},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "gmres",
                "preconditioner": "diagonal",
            },
        },
        "output": {
            "directory": "results",
            "frequency": 1,
            "fields": ["displacement", "stress", "strain"],
        },
        "optimization": {"ti_type": "f64"},
    }


def _remarks(folder, case):
    file = folder / "case.yaml"
    file.write_text(yaml.safe_dump(case))
    source = DocumentSource(format=SourceFormat.YAML, path=str(file))
    parsed = parse_document(file.read_bytes(), source)
    assert parsed.document is not None
    spec = prepare_tifem_run(parsed.document, repository_root=folder)
    assert spec.model_extra is not None
    return spec.model_extra["diagnostics"]


def test_a_clean_wedge_case_has_no_remarks(tmp_path, monkeypatch):
    install_elements(tmp_path / "site", monkeypatch)
    _wedge_mesh(tmp_path)
    loads = [
        {"type": "pressure", "region": "top", "value": 1.0e6},
        {"type": "pressure", "region": "x1", "value": 2.0e6},
    ]
    assert _remarks(tmp_path, _case(loads)) == []


def test_ambiguous_pressure_faces_are_a_finding_at_the_load(tmp_path, monkeypatch):
    from nw_capabilities.provider import DocumentRefusedError

    install_elements(tmp_path / "site", monkeypatch)
    path, _, _, labels = _wedge_mesh(tmp_path)
    # two sides that meet at an edge: the faces along the edge cannot be told apart
    corner = np.flatnonzero((labels[:, 0] == N[0]) | (labels[:, 1] == 0))
    path.write_text(
        path.read_text() + "*NSET, NSET=corner\n" + ", ".join(str(i + 1) for i in corner) + "\n"
    )
    case = _case([{"type": "pressure", "region": "corner", "value": 1.0e6}])
    with pytest.raises(DocumentRefusedError) as refused:
        _remarks(tmp_path, case)
    found = {item.pointer: item for item in refused.value.diagnostics}
    remark = found["/boundary_conditions/loads/0/region"]
    assert remark.code == "tifem.mesh.pressure_faces"
    assert "ambiguous" in remark.message


def test_a_face_set_satisfies_the_pressure_only(tmp_path, monkeypatch):
    """A Dirichlet condition or another load on the face set of a pressure needs a node set
    of that name."""
    from nw_capabilities.provider import DocumentRefusedError

    install_elements(tmp_path / "site", monkeypatch)
    _wedge_mesh(tmp_path)
    case = _case(
        [
            {"type": "pressure", "region": "top", "value": 1.0e6},
            {"type": "traction", "region": "top", "value": [0.0, 0.0, 1.0]},
        ]
    )
    held = {"field": "displacement", "region": "top", "components": ["z"], "value": 0.0}
    case["boundary_conditions"]["dirichlet"].append(held)
    with pytest.raises(DocumentRefusedError) as refused:
        _remarks(tmp_path, case)
    found = {item.pointer: item.code for item in refused.value.diagnostics}
    assert found == {
        "/boundary_conditions/dirichlet/3/region": "tifem.mesh.region_unknown",
        "/boundary_conditions/loads/1/region": "tifem.mesh.region_unknown",
    }


def test_the_inspection_of_a_wedge_file(tmp_path):
    path, nodes, wedges, _ = _wedge_mesh(tmp_path)
    result = invoke_tifem_operation(
        OperationRequest(
            app_id="tifem", operation_id=MESH_INSPECT_OPERATION_ID, input={"path": str(path)}
        ),
        repository_root=tmp_path,
    )
    assert result.ok and result.inspection is not None
    assert not result.inspection.diagnostics
    facts = {fact.label: fact.value for fact in result.inspection.facts}
    assert facts["Nodes"] == len(nodes) and facts["Elements, wedge6"] == len(wedges)
    table = next(item for item in result.inspection.tables if item.title == "Node sets")
    rows = {row[0]: row[1:] for row in table.rows}
    assert rows["z1"][0] == (N[0] + 1) * (N[1] + 1) and rows["z1"][3] == "1"


def _tables(folder):
    return {
        item.title: [
            dict(zip([column.label for column in item.columns], row, strict=True))
            for row in item.rows
        ]
        for item in summarize_run(folder).tables
    }


def _rule(order):
    """The 6-point rule of the wedge, with ``N`` and ``dN`` for the nodes in ``order``."""
    shapes = [wm.shape(*point) for point in wm.POINTS]
    return {
        "points": wm.POINTS,
        "weights": [1.0 / 6.0] * 6,
        "N": [N[order] for N, _ in shapes],
        "dN": [dN[order] for _, dN in shapes],
    }


@pytest.mark.parametrize("order", list(VTK_ORDERS.values()), ids=list(VTK_ORDERS))
def test_the_summary_weighs_distorted_wedges_by_their_volumes(tmp_path, order):
    _, nodes, wedges, _ = _wedge_mesh(tmp_path, perturb=0.3, seed=8)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(_case([])))
    volumes = wm.volume(nodes, wedges)
    rng = np.random.default_rng(3)
    stress = np.repeat(rng.normal(size=(len(wedges), 1, 6)), 6, axis=1)  # one value per wedge
    manager = FastDumpManager(tmp_path / "results", nGP=6, use_async=False)
    manager.write_mesh_once(nodes, wedges[:, order], np.full(len(wedges), 13))
    manager.begin_step(0, time=1.0, dt=1.0)
    manager.dump_field(stress, "stress")
    manager.end_step()
    manager.close()

    summary = summarize_run(tmp_path)
    facts = {fact.label: fact.value for fact in summary.facts}
    assert facts["Elements"] == len(wedges)
    assert facts["Volume"] == pytest.approx(volumes.sum(), rel=1e-6)
    (row,) = _tables(tmp_path)["Volume averages at every step"]
    expected = volumes @ stress[:, 0] / volumes.sum()
    shown = [row[f"stress {part}"] for part in ("xx", "yy", "zz", "xy", "xz", "yz")]
    error = np.abs(np.array(shown) - expected).max() / np.abs(stress).max()
    print(f"RESULT volume average of distorted wedges against the exact volumes: {error:.3e}")
    assert error <= 1e-6  # the dump stores single precision
    # the plain mean differs, so the weights are seen
    assert np.abs(stress[:, 0].mean(axis=0) - expected).max() > 1e-3 * np.abs(stress).max()


@pytest.mark.parametrize("order", list(VTK_ORDERS.values()), ids=list(VTK_ORDERS))
def test_the_summary_weighs_the_points_of_a_table_element_by_their_volumes(tmp_path, order):
    """Where the raw output records the element's rule, each point counts with its weight
    times ``|det J|``: a stress linear in the height on distorted wedges gives the volume
    average of an independent integration."""
    _, nodes, wedges, _ = _wedge_mesh(tmp_path, perturb=0.3, seed=8)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(_case([])))
    base, slope = np.arange(1.0, 7.0), np.array([3.0, -2.0, 5.0, 1.0, -4.0, 2.0])
    heights = np.einsum("qa,ea->eq", [wm.shape(*q)[0] for q in wm.POINTS], nodes[wedges][..., 2])
    stress = base + heights[..., None] * slope
    manager = FastDumpManager(tmp_path / "results", nGP=6, use_async=False, quadrature=_rule(order))
    manager.write_mesh_once(nodes, wedges[:, order], np.full(len(wedges), 13))
    manager.begin_step(0, time=1.0, dt=1.0)
    manager.dump_field(stress, "stress", location="point")
    manager.end_step()
    manager.close()

    volumes = wm.volume(nodes, wedges)
    facts = {fact.label: fact.value for fact in summarize_run(tmp_path).facts}
    assert facts["Volume"] == pytest.approx(volumes.sum(), rel=1e-6)
    (row,) = _tables(tmp_path)["Volume averages at every step"]
    centroid_height = volumes @ wm.volume_average(nodes, wedges, lambda x: x[..., 2])[:, 0]
    expected = base + centroid_height / volumes.sum() * slope
    shown = [row[f"stress {part}"] for part in ("xx", "yy", "zz", "xy", "xz", "yz")]
    error = np.abs(np.array(shown) - expected).max() / np.abs(expected).max()
    print(f"RESULT volume average of a linear stress on distorted wedges: {error:.3e}")
    assert error <= 1e-6  # the dump stores single precision
    # equal weights for the points of an element differ, so the shares are seen
    plain = volumes @ stress.mean(axis=1) / volumes.sum()
    assert np.abs(plain - expected).max() > 1e-4 * np.abs(expected).max()


def test_the_extremes_of_scalar_states_name_their_places(tmp_path):
    """120 nodes and 120 wedges: the record of each field tells a node from an element and
    from a point; a state of the points gets its range and the place of its highest value."""
    nodes, wedges, _ = wm.wedge_grid(3, 5, 4, perturb=0.2, seed=6)
    assert len(nodes) == len(wedges) == 120
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(_case([])))
    order = VTK_ORDERS["VTK before 9.7"]
    rng = np.random.default_rng(5)
    fields = {
        "p": (rng.uniform(0.0, 1.0, size=(120, 6)), "point"),
        "temperature": (rng.uniform(300.0, 400.0, size=120), "node"),
        "eroded": (rng.uniform(0.0, 1.0, size=120), "element"),
    }
    manager = FastDumpManager(tmp_path / "results", nGP=6, use_async=False, quadrature=_rule(order))
    manager.write_mesh_once(nodes, wedges[:, order], np.full(len(wedges), 13))
    manager.begin_step(0, time=1.0, dt=1.0)
    for name, (values, location) in fields.items():
        manager.dump_field(values, name, location=location)
    manager.end_step()
    manager.close()

    rows = {row["field"]: row for row in _tables(tmp_path)["Lowest and highest value at step 0"]}
    assert set(rows) == set(fields)
    p = fields["p"][0].astype(np.float32)
    element, point = np.unravel_index(p.argmax(), p.shape)
    place = wm.shape(*wm.POINTS[point])[0] @ nodes[wedges[element]]
    assert rows["p"]["highest"] == pytest.approx(p.max(), rel=1e-6)
    assert rows["p"]["lowest"] == pytest.approx(p.min(), abs=1e-6)
    shown = "(" + ", ".join(f"{v:.6g}" for v in place.astype(np.float32)) + ")"
    assert rows["p"]["highest at"] == f"point {point} of an element, at {shown}"
    node = int(fields["temperature"][0].argmax())
    assert rows["temperature"]["highest at"].startswith("node at (")
    assert (
        rows["temperature"]["highest at"]
        == "node at ("
        + ", ".join(f"{v:.6g}" for v in nodes[node].astype(np.float32).astype(float))
        + ")"
    )
    assert rows["eroded"]["highest at"].startswith("element at (")


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_the_summary_of_a_finished_wedge_run(tmp_path, monkeypatch):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    install_elements(tmp_path / "site", monkeypatch)
    _, nodes, wedges, _ = _wedge_mesh(tmp_path)
    loads = [
        {"type": "pressure", "region": "top", "value": 1.0e8},
        {"type": "pressure", "region": "x1", "value": 1.0e8},
        {"type": "pressure", "region": "y1", "value": 1.0e8},
    ]
    case = _case(loads)
    case["solver"]["mechanical"].update(rtol=1.0e-12, atol=1.0e-6)  # forces of 1e7 N
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(case))
    monkeypatch.chdir(tmp_path)
    config = SimConfig(**case)
    assert config.output.format == "vtu"
    UnifiedSimManager(config=config).run()

    summary = summarize_run(tmp_path)
    assert summary.output["steps"] == [0, 1]
    facts = {fact.label: fact.value for fact in summary.facts}
    assert facts["Elements"] == len(wedges)
    assert facts["Volume"] == pytest.approx(wm.volume(nodes, wedges).sum(), rel=1e-6)
    last = _tables(tmp_path)["Volume averages at every step"][-1]
    # A hydrostatic pressure p = 1e8 on three sides held by the other three, small strain.
    # The strain is uniform, eps = sigma / (3 K) in every direction, and the load follows the
    # faces, whose area is (1 + eps)^2 times the first: sigma = -p (1 + sigma / (3 K))^2.
    three_k = 200.0e9 / (1.0 - 2.0 * 0.3)
    stress = -1.0e8
    for _ in range(50):
        stress = -1.0e8 * (1.0 + stress / three_k) ** 2
    for part in ("xx", "yy", "zz"):
        assert last[f"stress {part}"] == pytest.approx(stress, rel=1e-5)
    for part in ("xy", "xz", "yz"):
        assert abs(last[f"stress {part}"]) <= 1e-6 * abs(stress)
    for part in ("xx", "yy", "zz"):
        assert last[f"strain {part}"] == pytest.approx(stress / three_k, rel=1e-5)
    errors = [abs(last[f"stress {part}"] / stress - 1.0) for part in ("xx", "yy", "zz")]
    print(f"RESULT summary of a wedge run: stress zz {last['stress zz']:.9e}, "
          f"follower solution {stress:.9e}, largest relative error {max(errors):.2e}")  # fmt: skip

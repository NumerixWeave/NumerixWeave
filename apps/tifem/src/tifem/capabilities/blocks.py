"""A complete TiFEM case for a block pulled or pressed along one axis.

The mesh is a regular grid of HEX8 elements, written as an Abaqus file with every face as a node
set, so no mesh generator is needed. With free sides a block of one material is in the uniaxial
stress of a bar, which makes it a test of a material card as well as a start for other cases.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

BLOCK = "case.generate.block"
TITLE = "Block under tension or compression"
DESCRIPTION = (
    "A block of hexahedra from its size, with a node set on every face: elastic, with power-law "
    "plasticity, or a stack of unidirectional plies, with or without a round hole, stretched "
    "along one axis."
)
#: More elements than this are not an example any more, and the text file becomes very large.
MAX_ELEMENTS = 2_000_000
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))


class _Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PlasticityInputs(_Inputs):
    """Isotropic hardening: yield stress = sigma0 + K * ((p + p0)^n - p0^n), with p the
    equivalent plastic strain and the fixed shift p0 = 1e-4."""

    sigma0: float = Field(gt=0, description="Initial yield stress.")
    K: float = Field(gt=0, description="Hardening coefficient K, a stress.")
    n: float = Field(gt=0, le=1, description="Hardening exponent n; 1 is linear hardening.")


class MaterialInputs(_Inputs):
    E: float = Field(gt=0, description="Young's modulus.")
    nu: float = Field(gt=-1, lt=0.5, description="Poisson's ratio.")
    rho: float = Field(
        default=1.0, gt=0, description="Density. A quasi-static run does not use it."
    )
    plasticity: PlasticityInputs | None = Field(
        default=None, description="Leave out for a linear elastic block."
    )


class PlyInputs(_Inputs):
    """A transversely isotropic ply: direction 1 is the fibre, 2 and 3 are across it."""

    E1: float = Field(gt=0, description="Young's modulus along the fibre.")
    E2: float = Field(gt=0, description="Young's modulus across the fibre.")
    G12: float = Field(gt=0, description="Shear modulus along the fibre.")
    nu12: float = Field(
        gt=-1, lt=1, description="Contraction across the fibre when loaded along it."
    )
    nu23: float = Field(gt=-1, lt=1, description="Poisson's ratio in the plane across the fibre.")
    rho: float = Field(
        default=1.0, gt=0, description="Density. A quasi-static run does not use it."
    )

    def stiffness(self) -> list[list[float]]:
        """The 6x6 stiffness in the order 11, 22, 33, 12, 13, 23."""
        # Deferred import: ticonstit pulls in taichi.
        from ticonstit.utils.elastic_tensor import (
            orthotropic_C4_from_engineering_constants,
            tensor4_to_voigt_pattern1,
        )

        try:
            tensor = orthotropic_C4_from_engineering_constants(
                E1=self.E1,
                E2=self.E2,
                E3=self.E2,
                nu12=self.nu12,
                nu13=self.nu12,
                nu23=self.nu23,
                G12=self.G12,
                G13=self.G12,
                G23=self.E2 / (2.0 * (1.0 + self.nu23)),
            )
        except ValueError as error:
            raise ValueError(
                "no material has these constants of the ply: check nu12 and nu23 against E1 and E2"
            ) from error
        return [[float(value) for value in row] for row in tensor4_to_voigt_pattern1(tensor)]


class LaminateInputs(_Inputs):
    """Plies of equal thickness, stacked along z from zmin to zmax."""

    ply: PlyInputs = Field(description="The unidirectional ply.")
    angles_deg: list[float] = Field(
        min_length=1,
        max_length=200,
        description="Fibre angle of every ply in degrees, from x towards y.",
    )


class HoleInputs(_Inputs):
    """A round hole along z through the middle of the block."""

    diameter: float = Field(gt=0)
    rings: int = Field(
        default=24, ge=1, le=1000, description="Number of elements from the hole to the edge."
    )
    growth: float = Field(
        default=10.0,
        ge=1,
        le=1000,
        description="Size of the outermost ring of elements over that of the ring at the hole.",
    )


class BlockInputs(_Inputs):
    """Stresses in Pa go with lengths in m, stresses in MPa with lengths in mm."""

    size: tuple[float, float, float] = Field(description="Length of the block along x, y and z.")
    elements: tuple[int, int, int] = Field(
        default=(8, 8, 8), description="Number of elements along x, y and z."
    )
    material: MaterialInputs | None = Field(
        default=None, description="One material for the whole block. Give this or laminate."
    )
    laminate: LaminateInputs | None = Field(
        default=None, description="A stack of elastic plies in place of material."
    )
    hole: HoleInputs | None = Field(
        default=None,
        description="For open-hole tension or compression along x or y. The numbers in elements "
        "then count along the outer edges, and the middle plane of a symmetric stack is zmin.",
    )
    axis: Literal["x", "y", "z"] = Field(default="z", description="Direction of the stretch.")
    strain: float = Field(
        ge=-0.5,
        le=1.0,
        description="Change of length over length at the end; negative for compression.",
    )
    sides: Literal["free", "held"] = Field(
        default="free",
        description="free: uniaxial stress. held: the sides cannot move out "
        "but still slide, uniaxial strain.",
    )
    steps: int = Field(default=10, ge=1, le=10_000, description="Load steps of equal size.")
    formulation: Literal["small_strain", "total_lagrangian"] = Field(
        default="total_lagrangian",
        description="total_lagrangian follows large deformations. small_strain is for strains "
        "below about one percent.",
    )

    @model_validator(mode="after")
    def _is_possible(self) -> BlockInputs:
        if min(self.size) <= 0:
            raise ValueError("every length in size must be above zero")
        if min(self.elements) < 1:
            raise ValueError("every number in elements must be at least 1")
        count = int(np.prod(self.elements, dtype=np.int64))
        if count > MAX_ELEMENTS:
            raise ValueError(f"the block would have {count} elements; the limit is {MAX_ELEMENTS}")
        if self.strain == 0:
            raise ValueError("strain is zero, so the block would not be loaded")
        if (self.material is None) == (self.laminate is None):
            raise ValueError("give either material or laminate")
        if self.laminate is not None and self.elements[2] % len(self.laminate.angles_deg):
            raise ValueError(
                f"{self.elements[2]} elements along z cannot be shared equally by "
                f"{len(self.laminate.angles_deg)} plies"
            )
        if self.hole is not None:
            self._check_hole(self.hole)
        if self.laminate is not None and self.formulation == "small_strain":
            raise ValueError("turned plies need formulation total_lagrangian")
        if self.material is None:
            return self
        if self.material.plasticity is not None and self.formulation == "small_strain":
            raise ValueError("the hardening law here needs formulation total_lagrangian")
        return self

    def _check_hole(self, hole: HoleInputs) -> None:
        if hole.diameter >= 0.9 * min(self.size[:2]):
            raise ValueError("the hole is wider than 0.9 of the block")
        if self.axis == "z":
            raise ValueError("a block with a hole is stretched along x or y")
        if self.elements[0] % 2 or self.elements[1] % 2:
            raise ValueError("a block with a hole needs even numbers of elements along x and y")
        count = 2 * (self.elements[0] + self.elements[1]) * hole.rings * self.elements[2]
        if count > MAX_ELEMENTS:
            raise ValueError(f"the block would have {count} elements; the limit is {MAX_ELEMENTS}")


def _write_mesh(
    file: Path,
    points: np.ndarray,
    layers: list[np.ndarray],
    node_sets: dict[str, np.ndarray],
) -> None:
    """Write a new Abaqus file. ``layers`` holds the elements of every element set."""
    with file.open("x", encoding="ascii") as handle:
        handle.write("*HEADING\nGenerated block\n*NODE\n")
        handle.writelines(
            f"{number}, {x:.12g}, {y:.12g}, {z:.12g}\n"
            for number, (x, y, z) in enumerate(points, start=1)
        )
        number = 0
        for name, rows in enumerate(layers):
            handle.write(f"*ELEMENT, TYPE=C3D8, ELSET={name}\n")
            for nodes in (rows + 1).tolist():
                number += 1
                handle.write(f"{number}, {', '.join(map(str, nodes))}\n")
        for label, members in node_sets.items():
            nodes = (np.sort(members) + 1).tolist()
            handle.write(f"*NSET, NSET={label}\n")
            handle.writelines(
                ", ".join(map(str, nodes[at : at + 12])) + "\n" for at in range(0, len(nodes), 12)
            )


def _faces(points: np.ndarray, size: tuple[float, float, float]) -> dict[str, np.ndarray]:
    """The nodes on the six faces. The generators put these nodes exactly on the faces."""
    return {
        f"{name}{side}": np.flatnonzero(points[:, axis] == place)
        for axis, name in enumerate("xyz")
        for side, place in (("min", 0.0), ("max", size[axis]))
    }


def _layers(elements: np.ndarray, layers: int) -> list[np.ndarray]:
    """Split elements, given as (in the plane, along z, 8), into equal layers along z."""
    return [part.reshape(-1, 8) for part in np.split(elements, layers, axis=1)]


def write_block_mesh(
    file: Path,
    size: tuple[float, float, float],
    elements: tuple[int, int, int],
    layers: int = 1,
) -> None:
    """Write the regular mesh as a new Abaqus file, with its faces as node sets.

    ``layers`` splits the elements along z into that many element sets, named 0, 1, 2 and so on.
    """
    counts = tuple(number + 1 for number in elements)
    ids = np.arange(int(np.prod(counts))).reshape(counts)
    axes = [np.linspace(0.0, length, count) for length, count in zip(size, counts, strict=True)]
    points = np.stack([grid.reshape(-1) for grid in np.meshgrid(*axes, indexing="ij")], axis=1)
    nx, ny, nz = elements
    connectivity = np.stack(
        [ids[i : i + nx, j : j + ny, k : k + nz] for i, j, k in _CORNERS], axis=-1
    ).reshape(nx * ny, nz, 8)
    _write_mesh(file, points, _layers(connectivity, layers), _faces(points, size))


def write_open_hole_mesh(
    file: Path,
    size: tuple[float, float, float],
    elements: tuple[int, int, int],
    hole: HoleInputs,
    layers: int = 1,
) -> None:
    """Write the block with its hole: rings of elements that turn from a circle into the edge.

    Besides the faces it has the node sets ``hole`` and, for holding the block against a sideways
    motion, ``xmin_middle`` and ``ymin_middle``: the middle line of these two faces.
    """
    length, width, height = size
    nx, ny, nz = elements
    along_x, along_y = np.linspace(0.0, length, nx + 1), np.linspace(0.0, width, ny + 1)
    # Once around the edge, against the clock, without repeating a corner.
    edge = np.concatenate(
        [
            np.stack([along_x[:-1], np.zeros(nx)], axis=1),
            np.stack([np.full(ny, length), along_y[:-1]], axis=1),
            np.stack([along_x[:0:-1], np.full(nx, width)], axis=1),
            np.stack([np.zeros(ny), along_y[:0:-1]], axis=1),
        ]
    )
    middle = np.array([length / 2, width / 2])
    out = edge - middle
    circle = middle + 0.5 * hole.diameter * out / np.linalg.norm(out, axis=1, keepdims=True)
    steps = np.geomspace(1.0, hole.growth, hole.rings)
    share = np.concatenate([[0.0], np.cumsum(steps) / steps.sum()])[:, None, None]
    plane = (1.0 - share) * circle + share * edge
    plane[-1] = edge
    around, heights = len(edge), np.linspace(0.0, height, nz + 1)
    flat = np.repeat(plane.reshape(-1, 2), nz + 1, axis=0)
    points = np.column_stack([flat, np.tile(heights, len(plane) * around)])
    ids = np.arange(len(points)).reshape(hole.rings + 1, around, nz + 1)
    ring = np.concatenate([ids, ids[:, :1]], axis=1)
    connectivity = np.stack(
        [ring[i : i + hole.rings, j : j + around, k : k + nz] for i, j, k in _CORNERS], axis=-1
    ).reshape(hole.rings * around, nz, 8)
    sets = _faces(points, size)
    sets["hole"] = ids[0].reshape(-1)
    sets["xmin_middle"] = sets["xmin"][points[sets["xmin"], 1] == along_y[ny // 2]]
    sets["ymin_middle"] = sets["ymin"][points[sets["ymin"], 0] == along_x[nx // 2]]
    _write_mesh(file, points, _layers(connectivity, layers), sets)


def _held(region: str, axis: str, value: Any = 0.0) -> dict[str, Any]:
    return {"field": "displacement", "region": region, "components": [axis], "value": value}


def _uniform_card(material: MaterialInputs) -> dict[str, Any]:
    card: dict[str, Any] = {
        "id": 0,
        "regions": [0],
        "type": "Elastic",
        "Elastic": {"E": material.E, "nu": material.nu, "rho": material.rho},
    }
    if material.plasticity is not None:
        card["type"] = "PowerLawSimp"
        card["Plastic"] = material.plasticity.model_dump()
        # The plastic laws ask for thermal constants. No share of the work turns into heat.
        card["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0, "QT_factor": 0.0}
    return card


def _laminate_card(laminate: LaminateInputs) -> dict[str, Any]:
    """One stiffness for all plies, turned about z in each of them."""
    angles = laminate.angles_deg
    # Elements without an assignment use the first entry, which therefore has no rotation.
    turns = [0.0, *sorted({angle for angle in angles if angle != 0.0})]
    return {
        "id": 0,
        "regions": list(range(len(angles))),
        "type": "Elastic",
        "Elastic": {
            "model": "anisotropic",
            "C_voigt": laminate.ply.stiffness(),
            "rho": laminate.ply.rho,
        },
        "orientation": {
            "palette": [
                {"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": math.radians(turn)}
                for turn in turns
            ],
            "assignments": [
                {
                    "orient_id": index,
                    "regions": [layer for layer, angle in enumerate(angles) if angle == turn],
                }
                for index, turn in enumerate(turns)
                if turn in angles
            ],
        },
    }


def _document(name: str, mesh: str, inputs: BlockInputs) -> dict[str, Any]:
    fields = ["displacement", "stress", "strain"]
    if inputs.laminate is not None:
        card = _laminate_card(inputs.laminate)
    else:
        assert inputs.material is not None
        card = _uniform_card(inputs.material)
        if inputs.material.plasticity is not None:
            fields.append("peeq")
    end = float(inputs.steps)
    ramp = {
        "type": "ramp",
        "start": 0.0,
        "end": inputs.strain * inputs.size["xyz".index(inputs.axis)],
        "t_start": 0.0,
        "t_end": end,
    }
    conditions = [_held(f"{axis}min", axis) for axis in "xyz"]
    if inputs.hole is not None and inputs.sides == "free":
        # The sides bend towards the hole, so only one line may hold the block sideways.
        side = "y" if inputs.axis == "x" else "x"
        conditions["xyz".index(side)] = _held(f"{inputs.axis}min_middle", side)
    if inputs.sides == "held":
        conditions += [_held(f"{axis}max", axis) for axis in "xyz" if axis != inputs.axis]
    conditions.append(_held(f"{inputs.axis}max", inputs.axis, ramp))
    return {
        "name": name,
        "mesh": {
            "file": mesh,
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0,
            "integration": "full",
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": inputs.formulation,
                "analysis_type": "quasi_static",
            }
        },
        "materials": [card],
        "boundary_conditions": {"dirichlet": conditions},
        "solver": {
            "time": {"total": end, "n_steps": inputs.steps, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-8,
                "maxiter": 200,
                "line_search": "armijo",
            },
        },
        "output": {"format": "vtu", "frequency": 1, "fields": fields},
        "optimization": {"ti_type": "f64"},
    }


def generate_block(parameters: dict[str, Any], case_file: Path) -> dict[str, Any]:
    """Write the mesh beside ``case_file`` and return the case.

    Never overwrites a file. Raises ``ValueError`` (which a validation error is) for a block that
    cannot be built from ``parameters``.
    """
    # The parameters come from JSON, where a tuple is a list.
    inputs = BlockInputs.model_validate_json(json.dumps(parameters))
    mesh = case_file.with_suffix(".inp")
    # The case comes first: a ply without a stiffness must not leave a mesh behind.
    case = _document(case_file.stem, mesh.name, inputs)
    layers = 1 if inputs.laminate is None else len(inputs.laminate.angles_deg)
    node_sets = [f"{axis}{side}" for axis in "xyz" for side in ("min", "max")]
    if inputs.hole is None:
        write_block_mesh(mesh, inputs.size, inputs.elements, layers)
    else:
        write_open_hole_mesh(mesh, inputs.size, inputs.elements, inputs.hole, layers)
        node_sets += ["hole", "xmin_middle", "ymin_middle"]
    return {
        "authored": case,
        "files": [mesh.name],
        "node_sets": node_sets,
    }


__all__ = [
    "BLOCK",
    "DESCRIPTION",
    "TITLE",
    "BlockInputs",
    "generate_block",
    "write_block_mesh",
    "write_open_hole_mesh",
]

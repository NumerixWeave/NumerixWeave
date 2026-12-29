"""Complete TiFFT cases for the elastic constants of a woven or laminated cell.

The geometry of a fabric comes from NW Microgen (``nw-microgen``), an optional package; a stack
of plies is built here. This module turns the voxels into the phases of a TiFFT case, gives
every phase its fibre direction, and writes the constants and six load steps from which a run
summary derives the effective stiffness.
Nothing here is estimated: every number is an input of the caller or follows from one.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

MISSING_GENERATOR = (
    "The package nw-microgen is not installed. It builds the cell; install it beside "
    "NumerixWeave with 'uv pip install nw-microgen'."
)
#: Strain components in the order of the load steps.
_LOADS = ("eps_xx", "eps_yy", "eps_zz", "eps_yz", "eps_zx", "eps_xy")
#: A cell with more voxels is refused; it would not be an example any more.
_MAX_VOXELS = 512**3
_WEAVES: dict[str, dict[str, Any]] = {
    "plain": {"kind": "plain"},
    "twill 2/2": {"kind": "twill", "over": 2, "under": 2, "step": 1},
    "satin 5": {"kind": "satin", "harness": 5, "step": 2},
}


class _Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class IsotropicInputs(_Inputs):
    """An isotropic linear elastic material."""

    E: float = Field(gt=0, description="Young's modulus, in the stress unit of the case.")
    nu: float = Field(gt=-1, lt=0.5, description="Poisson's ratio.")

    def constants(self) -> dict[str, float]:
        return {
            "K": self.E / (3.0 * (1.0 - 2.0 * self.nu)),
            "G": self.E / (2.0 * (1.0 + self.nu)),
        }


class FibrousInputs(_Inputs):
    """A transversely isotropic material: direction 1 is the fibre, 2 and 3 are across it."""

    E1: float = Field(gt=0, description="Young's modulus along the fibre.")
    E2: float = Field(gt=0, description="Young's modulus across the fibre.")
    G12: float = Field(gt=0, description="Shear modulus along the fibre.")
    nu12: float = Field(
        gt=-1, lt=1, description="Contraction across the fibre when loaded along it."
    )
    nu23: float = Field(gt=-1, lt=1, description="Poisson's ratio in the plane across the fibre.")

    @model_validator(mode="after")
    def _is_stable(self) -> FibrousInputs:
        if np.linalg.eigvalsh(self._compliance()).min() <= 0.0:
            raise ValueError(
                "no material has these constants: some deformation would release energy. "
                "Check nu12 and nu23 against E1 and E2."
            )
        return self

    def _compliance(self) -> np.ndarray:
        """Compliance of the normal components."""
        cross, plane = -self.nu12 / self.E1, -self.nu23 / self.E2
        return np.array(
            [[1 / self.E1, cross, cross], [cross, 1 / self.E2, plane], [cross, plane, 1 / self.E2]]
        )

    def stiffness(self) -> list[list[float]]:
        """The 6x6 stiffness in the order 11, 22, 33, 12, 13, 23."""
        result = np.zeros((6, 6))
        normal = np.linalg.inv(self._compliance())
        result[:3, :3] = 0.5 * (normal + normal.T)
        result[3, 3] = result[4, 4] = self.G12
        result[5, 5] = self.E2 / (2.0 * (1.0 + self.nu23))
        return [[float(value) for value in row] for row in result]


class _CellInputs(_Inputs):
    strain: float = Field(
        default=1.0e-3, gt=0, le=0.01, description="Size of each of the six applied strains."
    )

    @model_validator(mode="after")
    def _is_affordable(self) -> _CellInputs:
        count = int(np.prod(self.shape(), dtype=np.int64))
        if count > _MAX_VOXELS:
            raise ValueError(f"the cell would have {count} voxels; the limit is {_MAX_VOXELS}")
        return self

    def shape(self) -> tuple[int, int, int]:
        raise NotImplementedError


class WovenCellInputs(_CellInputs):
    """One repeat of a fabric layer. All lengths are in one unit of your choice."""

    weave: Literal["plain", "twill 2/2", "satin 5"] = Field(
        default="plain", description="Over/under pattern of the fabric."
    )
    tow_spacing: float = Field(gt=0, description="Distance between neighbouring tows.")
    tow_width: float = Field(gt=0, description="Width of a tow; at most the spacing.")
    tow_height: float = Field(gt=0, description="Height of a tow.")
    layer_thickness: float = Field(
        gt=0, description="Height of the cell; at least two tow heights and the gap."
    )
    crossover_gap: float = Field(
        default=0.0, ge=0, description="Matrix between two tows where they cross."
    )
    voxels_per_tow: int = Field(default=16, ge=4, le=128, description="Voxels per tow spacing.")
    voxels_through_thickness: int = Field(default=16, ge=4, le=512)
    directions_per_tow: int = Field(
        default=5,
        ge=1,
        le=31,
        description="A tow goes up and down. Its fibre direction is taken in this many steps, "
        "each a phase of its own.",
    )
    matrix: IsotropicInputs = Field(description="The matrix between the tows.")
    tow: FibrousInputs = Field(description="An impregnated tow, fibre and matrix together.")

    @model_validator(mode="after")
    def _fits(self) -> WovenCellInputs:
        if self.tow_width > self.tow_spacing:
            raise ValueError("tow_width is larger than tow_spacing")
        needed = 2.0 * self.tow_height + self.crossover_gap
        if self.layer_thickness < needed:
            raise ValueError(
                f"layer_thickness {self.layer_thickness:g} is below two tow heights and the gap, "
                f"{needed:g}"
            )
        return self

    def shape(self) -> tuple[int, int, int]:
        tows = {"plain": 2, "twill 2/2": 4, "satin 5": 5}[self.weave]
        along = tows * self.voxels_per_tow
        return along, along, self.voxels_through_thickness


class LaminateCellInputs(_CellInputs):
    """A stack of unidirectional plies, from the bottom to the top."""

    angles_deg: list[float] = Field(
        min_length=1,
        max_length=64,
        description="Fibre angle of every ply in degrees, from x towards y.",
    )
    ply_thickness: float = Field(gt=0, description="Thickness of each ply.")
    voxels_per_ply: int = Field(default=4, ge=1, le=64)
    ply: FibrousInputs = Field(description="The unidirectional ply.")

    def shape(self) -> tuple[int, int, int]:
        return 4, 4, len(self.angles_deg) * self.voxels_per_ply


class VoxelPhaseInputs(_Inputs):
    """The material of one phase: ``isotropic``, or ``fibrous`` with the direction of its fibre."""

    phase: int = Field(ge=0, description="The number of the phase in the voxel file.")
    name: str = Field(default="", max_length=60)
    isotropic: IsotropicInputs | None = None
    fibrous: FibrousInputs | None = None
    fibre_direction: tuple[float, float, float] | None = Field(
        default=None, description="Direction of the fibre in x, y, z; for a fibrous phase."
    )

    @model_validator(mode="after")
    def _is_one_material(self) -> VoxelPhaseInputs:
        if (self.isotropic is None) == (self.fibrous is None):
            raise ValueError("give either isotropic or fibrous constants")
        if (self.fibrous is None) != (self.fibre_direction is None):
            raise ValueError("fibre_direction belongs to a fibrous phase, which needs it")
        if self.fibre_direction is not None and np.linalg.norm(self.fibre_direction) < 1e-12:
            raise ValueError("fibre_direction has no length")
        return self


class VoxelCellInputs(_Inputs):
    """The elastic constants of a voxel file that you have."""

    voxels: str = Field(
        min_length=5,
        max_length=200,
        description="A .npz file with the array 'phase' (x, y, z), in the folder of the new case.",
    )
    spacing: float = Field(default=1.0, gt=0, description="Edge length of a voxel.")
    phases: list[VoxelPhaseInputs] = Field(
        min_length=1, max_length=256, description="One entry for every phase in the file."
    )
    strain: float = Field(
        default=1.0e-3, gt=0, le=0.01, description="Size of each of the six applied strains."
    )

    @model_validator(mode="after")
    def _is_a_plain_name(self) -> VoxelCellInputs:
        if Path(self.voxels).name != self.voxels or not self.voxels.lower().endswith(".npz"):
            raise ValueError("voxels is the plain name of a .npz file beside the new case")
        numbers = [item.phase for item in self.phases]
        if len(set(numbers)) != len(numbers):
            raise ValueError("a phase is given twice")
        return self


@dataclass(frozen=True)
class Phase:
    """One phase of the case. ``fibre`` and ``across`` are ``None`` for an isotropic one."""

    name: str
    elastic: dict[str, Any]
    fibre: tuple[float, float, float] | None = None
    across: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Cell:
    phase: np.ndarray
    spacing: tuple[float, float, float]
    phases: tuple[Phase, ...]
    #: Largest angle between a voxel's fibre and the direction of its phase, in degrees.
    direction_error: float
    #: The ``solver.fft`` block of the case; empty for the defaults.
    fft: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CellKind:
    title: str
    description: str
    inputs: type[_Inputs]
    #: Builds the voxels. ``None`` for a cell whose voxels exist.
    build: Callable[[Any], Cell] | None
    #: Whether the geometry comes from the optional package.
    needs_generator: bool = False


def generator_available() -> bool:
    return importlib.util.find_spec("nw_microgen") is not None


def _voxels(layers: list[dict[str, Any]], materials: list[str], inputs: _CellInputs, size: Any):
    """Run the generator on a flat stack of layers and return its volume."""
    from nw_microgen import ProjectSpec, generate_voxels

    length, width, height = size
    nx, ny, nz = inputs.shape()
    spec = ProjectSpec.model_validate(
        {
            "name": "cell",
            "void_material_id": 0,
            "materials": [{"id": index, "name": name} for index, name in enumerate(materials)],
            "domain": {"type": "flat", "length": length, "width": width},
            "laminate": {"layers": layers},
            "validation": {"periodic_axes": ["x", "y"]},
            "voxel": {
                "enabled": True,
                "spacing": [length / nx, width / ny, height / nz],
                "padding_cells": 0,
            },
            "mesh": {"enabled": False},
        }
    )
    volume = generate_voxels(spec)
    if tuple(volume.grid.shape) != (nx, ny, nz):
        raise ValueError(f"the generator returned {volume.grid.shape} voxels, not {(nx, ny, nz)}")
    return volume


def _unit(vector: np.ndarray) -> tuple[float, float, float]:
    x, y, z = vector / np.linalg.norm(vector)
    return float(x), float(y), float(z)


def _woven_cell(inputs: WovenCellInputs) -> Cell:
    tow = {
        "spacing": inputs.tow_spacing,
        "width": inputs.tow_width,
        "height": inputs.tow_height,
    }
    layer = {
        "type": "woven",
        "name": "fabric",
        "thickness": inputs.layer_thickness,
        "weave": {
            "pattern": _WEAVES[inputs.weave],
            "warp": tow,
            "weft": tow,
            "matrix_material_id": 1,
            "warp_material_id": 2,
            "weft_material_id": 3,
            "crossover_gap": inputs.crossover_gap,
        },
    }
    side = inputs.shape()[0] / inputs.voxels_per_tow * inputs.tow_spacing
    size = (side, side, inputs.layer_thickness)
    volume = _voxels([layer], ["void", "matrix", "warp", "weft"], inputs, size)
    material = volume.fields["material_id"]
    fibre = np.asarray(volume.fields["orientation_e1"], dtype=np.float64)
    phase = np.zeros(material.shape, dtype=np.int32)
    phases = [Phase("matrix", inputs.matrix.constants())]
    stiffness = {"model": "anisotropic", "C_voigt": inputs.tow.stiffness()}
    worst = 0.0
    for index, name in ((2, "warp"), (3, "weft")):
        inside = material == index
        directions = fibre[inside]
        if not len(directions):
            raise ValueError(f"the cell has no {name} voxel; use more voxels")
        slope = np.degrees(np.arcsin(np.clip(directions[:, 2], -1.0, 1.0)))
        steep = max(float(np.abs(slope).max()), 1.0e-9)
        count = inputs.directions_per_tow
        step = np.clip(((slope / steep + 1.0) / 2.0 * count).astype(int), 0, count - 1)
        ids = np.zeros(len(directions), dtype=np.int32)
        for part in np.unique(step):
            chosen = step == part
            along = _unit(directions[chosen].mean(axis=0))
            across = _unit(np.cross([0.0, 0.0, 1.0], along))
            cosine = np.clip(directions[chosen] @ np.array(along), -1.0, 1.0)
            worst = max(worst, float(np.degrees(np.arccos(cosine.min()))))
            ids[chosen] = len(phases)
            angle = np.degrees(np.arcsin(along[2]))
            phases.append(Phase(f"{name} at {angle:+.1f} deg", stiffness, along, across))
        phase[inside] = ids
    return Cell(phase, tuple(volume.grid.spacing), tuple(phases), worst)


def _laminate_cell(inputs: LaminateCellInputs) -> Cell:
    nx, ny, nz = inputs.shape()
    thickness = inputs.ply_thickness / inputs.voxels_per_ply
    phase = np.zeros((nx, ny, nz), dtype=np.int32)
    phases: list[Phase] = []
    stiffness = {"model": "anisotropic", "C_voigt": inputs.ply.stiffness()}
    angles = list(dict.fromkeys(inputs.angles_deg))
    for angle in angles:
        turn = np.radians(angle)
        along = _unit(np.array([np.cos(turn), np.sin(turn), 0.0]))
        across = _unit(np.array([-np.sin(turn), np.cos(turn), 0.0]))
        phases.append(Phase(f"ply at {angle:g} deg", stiffness, along, across))
    for number, angle in enumerate(inputs.angles_deg):
        layer = slice(number * inputs.voxels_per_ply, (number + 1) * inputs.voxels_per_ply)
        phase[:, :, layer] = angles.index(angle)
    # With the default Nyquist rule, plies of an odd number of voxels on an even grid can come out
    # too stiff in shear across the plies: a 0/90 stack of a carbon ply (G12 5, G23 3.5) by 3.2 %
    # with one voxel per ply, 0.35 % with three, 0.12 % with five. The native rule is exact for
    # layers.
    odd_plies = nz % 2 == 0 and inputs.voxels_per_ply % 2 == 1
    fft = {"mechanical_scheme": "rotated", "nyquist": "native"} if odd_plies else {}
    return Cell(phase, (thickness, thickness, thickness), tuple(phases), 0.0, fft)


CELLS: dict[str, CellKind] = {
    "case.generate.woven_cell": CellKind(
        "Elastic constants of a woven cell",
        "One repeat of a plain, twill or satin fabric in a matrix, with the fibre direction "
        "following the tows, under six unit strains.",
        WovenCellInputs,
        _woven_cell,
        needs_generator=True,
    ),
    "case.generate.laminate_cell": CellKind(
        "Elastic constants of a laminate",
        "A stack of unidirectional plies at given angles, under six unit strains.",
        LaminateCellInputs,
        _laminate_cell,
    ),
    "case.generate.voxel_cell": CellKind(
        "Elastic constants of a voxel file",
        "A voxel file of yours with the elastic constants of its phases, under six unit strains.",
        VoxelCellInputs,
        None,
    ),
}


def _material(index: int, phase: Phase) -> dict[str, Any]:
    card: dict[str, Any] = {
        "id": index,
        "phase": phase.name,
        "type": "Elastic",
        "Elastic": phase.elastic,
    }
    if phase.fibre is not None and phase.across is not None:
        entry = {"input_form": "two_vectors", "e1": list(phase.fibre), "e2": list(phase.across)}
        card["orientation"] = {"palette": [entry]}
    return card


def _document(name: str, cell: Cell, voxel_file: str, strain: float) -> dict[str, Any]:
    """Six steps, each with one strain component, so that a run gives the whole stiffness."""
    steps = len(_LOADS)
    components = [
        {
            "field": field,
            "value": {
                "type": "tabular",
                "table": [
                    [float(step + 1), strain if step == index else 0.0] for step in range(steps)
                ],
            },
        }
        for index, field in enumerate(_LOADS)
    ]
    return {
        "version": "1.0",
        "name": name,
        "grid": {"dims": list(cell.phase.shape), "spacing": list(cell.spacing), "periodic": True},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [_material(index, phase) for index, phase in enumerate(cell.phases)],
        "microstructure": {
            "type": "voxel_file",
            "params": {"type": "voxel_file", "path": voxel_file},
        },
        "loading": {"control": "strain", "components": components},
        "solver": {
            "time": {"total": float(steps), "n_steps": steps, "dt": 1.0},
            **({"fft": dict(cell.fft)} if cell.fft else {}),
            "mechanical": {
                "type": "implicit_stag",
                "linear_solver": "cg",
                "rtol": 1.0e-8,
                "atol": 1.0e-10,
                "maxiter": 2000,
            },
        },
        "output": {
            "format": "npz",
            "frequency": 1,
            "fields": ["stress", "strain", "phase_indicator"],
        },
        "optimization": {"ti_type": "f64"},
    }


def _existing_cell(inputs: VoxelCellInputs, folder: Path) -> Cell:
    file = folder / inputs.voxels
    if file.is_symlink() or not file.is_file():
        raise ValueError(f"there is no file {inputs.voxels} in the folder of the new case")
    with np.load(file, allow_pickle=False) as archive:
        if "phase" not in archive.files:
            raise ValueError(f"{inputs.voxels} has no array 'phase'; it has {archive.files}")
        voxels = np.asarray(archive["phase"])
    if voxels.ndim != 3 or voxels.dtype.kind not in "iu" or voxels.size == 0:
        raise ValueError(
            f"'phase' has {voxels.ndim} axes of type {voxels.dtype}, not three axes of integers"
        )
    if voxels.size > _MAX_VOXELS:
        raise ValueError(f"the file has {voxels.size} voxels; the limit is {_MAX_VOXELS}")
    given = {item.phase: item for item in inputs.phases}
    held = [int(value) for value in np.unique(voxels)]
    if set(held) != set(given):
        raise ValueError(
            f"the file has the phases {held[:20]} and the parameters describe {sorted(given)[:20]}"
        )
    if held != list(range(len(held))):
        raise ValueError(f"the phases must be numbered 0, 1, 2 and so on; the file has {held[:20]}")
    phases = []
    for number in held:
        item = given[number]
        name = item.name or f"phase {number}"
        if item.isotropic is not None:
            phases.append(Phase(name, item.isotropic.constants()))
        elif item.fibrous is not None and item.fibre_direction is not None:
            along = _unit(np.array(item.fibre_direction, dtype=np.float64))
            # Any direction across the fibre will do, because the material is the same in all.
            other = np.eye(3)[int(np.argmin(np.abs(along)))]
            across = _unit(np.cross(other, along))
            stiffness = {"model": "anisotropic", "C_voigt": item.fibrous.stiffness()}
            phases.append(Phase(name, stiffness, along, across))
    return Cell(voxels.astype(np.int32), (inputs.spacing,) * 3, tuple(phases), 0.0)


def generate_case(kind: str, parameters: dict[str, Any], case_file: Path) -> dict[str, Any]:
    """Write the voxels beside ``case_file`` and return the case and what is in the cell.

    Never overwrites a file. Raises ``ValueError`` (which a validation error is) for a cell that
    cannot be built from ``parameters``.
    """
    inputs = CELLS[kind].inputs.model_validate(parameters)
    build = CELLS[kind].build
    if build is None:
        cell = _existing_cell(inputs, case_file.parent)
        return _answer(case_file, cell, inputs.voxels, [], inputs.strain)
    cell = build(inputs)
    voxel_file = case_file.with_suffix(".npz")
    origin = {
        "generator": _generator_name() if CELLS[kind].needs_generator else "tifft",
        "kind": kind,
        "parameters": inputs.model_dump(mode="json"),
    }
    with voxel_file.open("xb") as handle:
        np.savez_compressed(
            handle,
            phase=cell.phase,
            spacing=np.asarray(cell.spacing),
            origin_json=np.asarray(json.dumps(origin, sort_keys=True)),
        )
    return _answer(case_file, cell, voxel_file.name, [voxel_file.name], inputs.strain)


def _answer(
    case_file: Path, cell: Cell, voxels: str, written: list[str], strain: float
) -> dict[str, Any]:
    counts = np.bincount(cell.phase.reshape(-1), minlength=len(cell.phases))
    return {
        "authored": _document(case_file.stem, cell, voxels, strain),
        "files": written,
        "phases": [
            {
                "id": index,
                "name": phase.name,
                "volume_fraction": round(float(counts[index] / cell.phase.size), 6),
                "fibre_direction": None
                if phase.fibre is None
                else [round(value, 6) for value in phase.fibre],
            }
            for index, phase in enumerate(cell.phases)
        ],
        "largest_direction_error_deg": round(cell.direction_error, 3),
    }


def _generator_name() -> str:
    try:
        return f"nw-microgen {metadata.version('nw-microgen')}"
    except metadata.PackageNotFoundError:  # imported from a source folder
        return "nw-microgen"


__all__ = ["CELLS", "MISSING_GENERATOR", "generate_case", "generator_available"]

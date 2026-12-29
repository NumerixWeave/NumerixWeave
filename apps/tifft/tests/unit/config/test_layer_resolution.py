"""The estimate behind the warning about layers that an even grid cannot resolve."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.loader import ConfigLoader
from tifft.Sim_managers.config.schema import MaterialConfig, SimConfig
from tifft.Sim_managers.layer_resolution import (
    THRESHOLD,
    describe,
    elastic_stiffness,
    layer_errors,
    unresolved_layers,
)
from tiprpo.pre import random_spheres, voxel_file

DEMOS = Path(__file__).resolve().parents[5] / "examples/fft/demos"
STRAINS = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _cards(contrast: float) -> list[dict[str, Any]]:
    return [
        {"id": 0, "type": "Elastic", "Elastic": {"E": contrast, "nu": 0.3, "rho": 1.0}},
        {"id": 1, "type": "Elastic", "Elastic": {"E": 1.0, "nu": 0.3, "rho": 1.0}},
    ]


def _materials(contrast: float) -> list[MaterialConfig]:
    return [MaterialConfig.model_validate(card) for card in _cards(contrast)]


def _config(dims, contrast: float = 10.0, **solver: Any) -> SimConfig:
    return ConfigLoader.from_dict(
        {
            "name": "layers",
            "grid": {"dims": list(dims), "spacing": 1.0},
            "materials": _cards(contrast),
            "microstructure": {"type": "voxel_file", "params": {"path": "unread.npz"}},
            "loading": {
                "control": "strain",
                "components": [{"field": name, "value": 0.0} for name in STRAINS],
            },
            "solver": {"time": {"total": 1.0, "n_steps": 1, "dt": 1.0}, **solver},
        }
    )


def _layer(size: int, thickness: int, axis: int) -> np.ndarray:
    """A soft layer at the start of ``axis`` on a grid that is four voxels wide elsewhere."""
    phases = np.zeros((size, 4, 4), dtype=np.int32)
    phases[:thickness] = 1
    return np.moveaxis(phases, 0, axis)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("thickness", [1, 2, 3, 5])
@pytest.mark.parametrize(("size", "contrast"), [(8, 10.0), (16, 10.0), (16, 1.6)])
def test_layers_have_the_error_of_the_closed_form(
    size: int, contrast: float, thickness: int, axis: int
) -> None:
    soft = np.full(size, 1.0 / contrast)
    soft[:thickness] = 1.0
    share = (soft * (-1.0) ** np.arange(size)).sum() / soft.sum()
    errors = layer_errors(_layer(size, thickness, axis), _materials(contrast))
    assert errors[axis] == pytest.approx(1.0 / (1.0 - share**2) - 1.0, abs=1e-12)
    assert max(errors[:axis] + errors[axis + 1 :]) < 1e-12


def _foreign_voxels(number: int) -> np.ndarray:
    """A soft layer of one voxel in 8^3 with ``number`` stiff voxels, and three soft outside."""
    phases = np.zeros((8, 8, 8), dtype=np.int32)
    phases[0] = 1
    phases[0, :number, 0] = 0
    phases[4, 0, :3] = 1
    return phases


def test_a_few_foreign_voxels_in_a_plane_do_not_hide_the_layers() -> None:
    phases = _foreign_voxels(5)
    assert [item.axis for item in unresolved_layers(_config(phases.shape), phases)] == ["x"]
    clean = layer_errors(_layer(8, 1, 0), _materials(10.0))
    assert layer_errors(phases, _materials(10.0)) == pytest.approx(clean, abs=1e-12)


def test_a_plane_with_less_than_nine_tenths_of_a_phase_is_no_layer() -> None:
    assert layer_errors(_foreign_voxels(7), _materials(10.0)) == (0.0, 0.0, 0.0)


def _inclusion(size: int, where: tuple[Any, ...], phase: int) -> np.ndarray:
    phases = np.full((size, size, size), 1 - phase, dtype=np.int32)
    phases[where] = phase
    return phases


@pytest.mark.parametrize(
    ("phases", "contrast"),
    [
        (_inclusion(4, (1, 1, 1), 0), 100.0),
        (_inclusion(8, (slice(None), slice(3, 6), slice(3, 6)), 0), 10.0),
        (_inclusion(8, (slice(4), 1), 1), 10.0),
    ],
    ids=["one stiff voxel", "stiff fibre", "half a soft layer"],
)
def test_cells_without_layers_through_the_cell_are_not_checked(
    phases: np.ndarray, contrast: float
) -> None:
    assert layer_errors(phases, _materials(contrast)) == (0.0, 0.0, 0.0)
    assert unresolved_layers(_config(phases.shape, contrast), phases) == ()


def test_the_warning_names_the_axis_the_error_and_what_helps() -> None:
    phases = _layer(16, 1, 2)
    [found] = unresolved_layers(_config(phases.shape), phases)
    assert (found.axis, found.voxels) == ("z", 16)
    text = describe([found], "component")
    assert f"about {100 * found.error:.1f} % too high across layers normal to z (16 voxels)" in text
    for part in (
        "solver.fft.nyquist is component",
        "an even number of voxels in each layer",
        "an odd number of voxels along z",
        "solver.fft.nyquist: native with mechanical_scheme rotated or fd",
        "elastic stiffness at the start, the largest error over tension and shear",
        "covers only layers that fill the cell",
    ):
        assert part in text


def test_plane_is_warned_like_component() -> None:
    phases = _layer(8, 1, 0)
    config = _config(phases.shape, fft={"nyquist": "plane"})
    assert [item.axis for item in unresolved_layers(config, phases)] == ["x"]


@pytest.mark.parametrize(
    ("phases", "solver"),
    [
        (_layer(8, 2, 1), {}),
        (_layer(9, 1, 1), {}),
        (np.zeros((8, 4, 4), dtype=np.int32), {}),
        (_layer(8, 1, 1), {"fft": {"mechanical_scheme": "rotated", "nyquist": "native"}}),
        (_layer(8, 1, 1), {"mechanical": {"formulation": "displacement_jfft"}}),
    ],
    ids=["even layer", "odd grid", "one phase", "native", "displacement"],
)
def test_no_warning_where_nothing_is_lost(phases: np.ndarray, solver: dict[str, Any]) -> None:
    assert unresolved_layers(_config(phases.shape, **solver), phases) == ()


def test_the_spheres_of_demo_04_are_not_taken_for_layers() -> None:
    folder = DEMOS / "04_linear_elasticity_spheres"
    config = ConfigLoader.load(folder / "config.yaml")
    phases = voxel_file(folder / "microstructure.npz")
    assert phases.shape == config.grid.dims and len(np.unique(phases)) == 2
    assert layer_errors(phases, config.materials) == (0.0, 0.0, 0.0)
    assert unresolved_layers(config, phases) == ()


def test_spheres_like_those_of_demo_01_are_not_taken_for_layers() -> None:
    """The volume fraction, radii and moduli of the demo, in a cell that is quick to fill."""
    phases = random_spheres((16, 16, 8), 2, volume_fraction=0.10, r_min=1.0, r_max=3.0, seed=42)
    moduli = ({"K": 17.3e3, "G": 8.0e3}, {"K": 5.77e3, "G": 1.0e3})
    materials = [
        MaterialConfig.model_validate({"id": number, "type": "Elastic", "Elastic": block})
        for number, block in enumerate(moduli)
    ]
    assert len(np.unique(phases)) == 2
    assert layer_errors(phases, materials) == (0.0, 0.0, 0.0)


def test_voxels_drawn_one_by_one_are_not_taken_for_layers() -> None:
    phases = np.random.default_rng(3).integers(0, 2, size=(16, 16, 16))
    assert layer_errors(phases, _materials(10.0)) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("formulation", ["small_strain", "finite_strain"])
@pytest.mark.parametrize("extra", [{}, {"Elastic": _cards(10.0)[1]["Elastic"]}])
def test_an_hgo_phase_gives_no_estimate(extra: dict[str, Any], formulation: str) -> None:
    """Also when the card has an Elastic block, which the law does not read."""
    fibre = {"a0": [1.0, 0.0, 0.0], "k1": 1.0, "k2": 1.0}
    rubber = {"model": "hgo", "mu": 1.0, "kappa": 10.0, "fibers": [fibre]}
    card = {"id": 1, "type": "HyperElasticHGO", "HGO": rubber, **extra}
    materials = [_materials(10.0)[0], MaterialConfig.model_validate(card)]
    assert layer_errors(_layer(8, 1, 0), materials, formulation) == (0.0, 0.0, 0.0)


def test_a_phase_without_a_material_gives_no_estimate() -> None:
    """The run itself refuses such a phase map."""
    assert layer_errors(3 * _layer(8, 1, 0), _materials(10.0)) == (0.0, 0.0, 0.0)


def test_a_plastic_phase_counts_with_its_elastic_constants() -> None:
    K, G = 1.0 / (3.0 * 0.4), 1.0 / 2.6
    plastic = {"K": K, "mu": G, "H": 0.1, "tauy0": 0.01}
    stiff, soft = _materials(10.0)
    yields = MaterialConfig.model_validate({"id": 1, "type": "J2FiniteStrain", "Plastic": plastic})
    phases = _layer(8, 1, 0)
    expected = layer_errors(phases, [stiff, soft], "finite_strain")
    assert expected[0] > THRESHOLD
    assert layer_errors(phases, [stiff, yields], "finite_strain") == pytest.approx(expected)


def test_anisotropic_layers_count_with_their_stiffness_matrix_at_finite_strain() -> None:
    """Both ways to write the law, and with E and nu that are equal in the two layers."""

    def cards(kind: str, block: str, **scalars: float) -> list[MaterialConfig]:
        return [
            MaterialConfig.model_validate(
                {
                    "id": number,
                    "type": kind,
                    block: {
                        "model": "anisotropic",
                        "C_voigt": (scale * np.diag([30.0, 20.0, 10.0, 8.0, 7.0, 6.0])).tolist(),
                        **scalars,
                    },
                }
            )
            for number, scale in enumerate((10.0, 1.0))
        ]

    phases = _layer(8, 1, 0)
    expected = layer_errors(phases, cards("Elastic", "Elastic"))
    assert expected[0] > THRESHOLD
    for materials in (
        cards("Elastic", "Elastic"),
        cards("Elastic", "Elastic", E=9.0, nu=0.2),
        cards("ElasticAnisotropic", "Anisotropic"),
    ):
        assert layer_errors(phases, materials, "finite_strain") == pytest.approx(expected)


def test_the_check_takes_the_formulation_of_the_case() -> None:
    rubber = {"model": "neo_hookean_logj", "E": 1.0, "nu": 0.3}
    card = {"id": 1, "type": "HyperElasticNeoHookeanLogJ", "NeoHookeanLogJ": rubber}
    phases = _layer(8, 1, 0)
    config = _config(phases.shape)
    config.materials[1] = MaterialConfig.model_validate(card)
    assert unresolved_layers(config, phases) == ()  # Small strain has no such law.
    config.physics.mechanics.formulation = "finite_strain"
    assert [item.axis for item in unresolved_layers(config, phases)] == ["x"]


def test_an_oriented_phase_is_turned_into_the_frame_of_the_cell() -> None:
    stiffness = np.diag([100.0, 20.0, 30.0, 4.0, 5.0, 6.0])
    quarter = {"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": np.pi / 2}
    card = {
        "id": 0,
        "type": "Elastic",
        "Elastic": {"model": "anisotropic", "C_voigt": stiffness.tolist()},
        "orientation": {"palette": [quarter]},
    }
    turned = elastic_stiffness(MaterialConfig.model_validate(card))
    assert turned is not None
    # x of the material points along y of the cell.
    assert turned[1, 1, 1, 1] == pytest.approx(100.0)
    assert turned[0, 0, 0, 0] == pytest.approx(20.0)
    assert turned[1, 2, 1, 2] == pytest.approx(5.0)
    assert turned[0, 2, 0, 2] == pytest.approx(6.0)


def test_an_oblique_orientation_gives_the_stress_that_the_kernels_compute() -> None:
    """30 degrees about (1, 2, 2) with all 21 constants: the strain is turned into the frame of the
    material and the stress back, so a transposed rotation or a wrong shear place shows."""
    seed = np.random.default_rng(7).normal(size=(6, 6))
    voigt = seed @ seed.T + 6.0 * np.eye(6)
    card = {
        "id": 0,
        "type": "Elastic",
        "Elastic": {"model": "anisotropic", "C_voigt": voigt.tolist()},
        "orientation": {
            "palette": [{"input_form": "axis_angle", "axis": [1.0, 2.0, 2.0], "angle": np.pi / 6}]
        },
    }
    turned = elastic_stiffness(MaterialConfig.model_validate(card))
    assert turned is not None

    n = np.array([1.0, 2.0, 2.0]) / 3.0
    cross = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    cosine, sine = np.sqrt(3.0) / 2.0, 0.5
    turn = cosine * np.eye(3) + sine * cross + (1.0 - cosine) * np.outer(n, n)
    for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        strain = np.zeros((3, 3))
        strain[i, j] = strain[j, i] = 1.0
        e = turn.T @ strain @ turn
        s = voigt @ [e[0, 0], e[1, 1], e[2, 2], 2 * e[0, 1], 2 * e[0, 2], 2 * e[1, 2]]
        own = np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])
        stress = np.einsum("abcd,cd->ab", turned, strain)
        assert np.allclose(stress, turn @ own @ turn.T, rtol=0.0, atol=1e-10)

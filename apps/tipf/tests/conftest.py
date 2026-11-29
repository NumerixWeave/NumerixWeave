"""tipf test configuration: one session Taichi init (CPU, f64), tier markers, shared fixtures.

Test files must not call ``ti.init()`` at import.
"""

import gc
import sys
import warnings
from pathlib import Path

import pytest

# ── src on path so ``import tipf`` works even if the package isn't installed ──
_SRC_DIR = Path(__file__).parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ── tiprpo src on path (tipf.Sim_managers.output_manager imports tiprpo) ──
_TIPRPO_SRC = Path(__file__).resolve().parents[3] / "libs" / "tiprpo" / "src"
if str(_TIPRPO_SRC) not in sys.path:
    sys.path.insert(0, str(_TIPRPO_SRC))

# ── tests/_helpers on path (not a package; import its modules by name) ──
_HELPERS = Path(__file__).resolve().parent / "_helpers"
if str(_HELPERS) not in sys.path:
    sys.path.insert(0, str(_HELPERS))


# ---------------------------------------------------------------------------
# Known third-party import-time warnings (message-scoped; tipf's own warnings
# are never filtered here)
# ---------------------------------------------------------------------------

#: ``(message regex, category)`` for warnings raised once while importing
#: third-party dependencies of tipf.
_THIRD_PARTY_IMPORT_WARNINGS = (
    # CPython 3.13 deprecates ``locale.getdefaultlocale``; taichi 1.7.4 calls it
    # at import (``taichi/_lib/utils.py``). Under ``-W error::DeprecationWarning``
    # it aborts collection of every Taichi-importing test module.
    (r"'locale\.getdefaultlocale' is deprecated", DeprecationWarning),
    # Taichi's size advisory for the module-level 6x6 ``ti.Matrix`` in
    # ``ticonstit.bricks.j2_small_strain`` (message carries an ANSI color prefix).
    (r".*Taichi matrices/vectors with .* entries are not suggested", UserWarning),
)


def _import_third_party_quietly() -> None:
    """Import taichi/ticonstit once with ONLY the known warnings ignored.

    Command-line ``-W`` filters take precedence over ini ``filterwarnings``, so
    an ini entry alone cannot keep ``-W error::DeprecationWarning`` from
    turning the taichi import-time warning into a collection error. Importing
    here (module-cached thereafter) under a local, message-scoped filter keeps
    such runs meaningful for tipf's own DeprecationWarnings.
    """
    with warnings.catch_warnings():
        for message, category in _THIRD_PARTY_IMPORT_WARNINGS:
            warnings.filterwarnings("ignore", message=message, category=category)
        try:
            import taichi  # noqa: F401

            import ticonstit  # noqa: F401
        except ImportError:
            pass


_import_third_party_quietly()


# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------


def pytest_configure(config):
    config.addinivalue_line("markers", "unit: Pure unit tests, no Taichi required")
    config.addinivalue_line("markers", "taichi: Requires Taichi runtime")
    config.addinivalue_line("markers", "slow: Slow tests (> 10 s)")
    # Same message-scoped ignores as ini filters, for any in-process re-emit
    # when no conflicting ``-W`` is given (silences the recurring UserWarning).
    config.addinivalue_line(
        "filterwarnings",
        "ignore:'locale.getdefaultlocale' is deprecated:DeprecationWarning",
    )
    config.addinivalue_line(
        "filterwarnings",
        "ignore:.*Taichi matrices/vectors with .* entries are not suggested:UserWarning",
    )


_TIERS = ("unit", "integration", "regression", "e2e")


def pytest_collection_modifyitems(items):
    """Apply the tier marker from the test file's directory."""
    for item in items:
        parts = set(item.path.parts)
        for tier in _TIERS:
            if tier in parts:
                item.add_marker(tier)
                break


# ---------------------------------------------------------------------------
# Taichi session fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def taichi_initialized():
    """Initialise Taichi once per test session (CPU, f64)."""
    try:
        import taichi as ti

        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
        yield ti
        gc.collect()
        ti.reset()
    except ImportError:
        yield None


@pytest.fixture
def skip_if_no_taichi(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("taichi not installed")


# ---------------------------------------------------------------------------
# Shared BoundaryPlan factory for direct model construction
# ---------------------------------------------------------------------------


@pytest.fixture
def uniform_boundary_plan(taichi_initialized):
    """Factory: ``plan = uniform_boundary_plan(grid, kind, fields={...})``.

    ``KKSModel`` / ``BinaryAllenCahn`` require an injected compiled
    ``BoundaryPlan`` (there is no ``boundary_plan=None`` fallback). ``fields``
    maps boundary field name -> component count; the default is the Binary
    single ``phis`` scalar, KKS callers pass ``{"phis": n_phases, "c":
    n_species}``. The plan must be compiled with the exact grid object handed
    to the model constructor.
    """
    if taichi_initialized is None:
        pytest.skip("taichi not installed")
    import taichi as ti

    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.Models.registry import BoundaryFieldSpec

    def _compile(grid, kind: str = "neumann", *, fields=None, dtype=ti.f64) -> BoundaryPlan:
        ndim = len(grid.d_size)
        specs = tuple(
            BoundaryFieldSpec(name, int(n)) for name, n in (fields or {"phis": 1}).items()
        )
        return BoundaryPlan.compile(
            BCConfig(fields={s.name: FieldBCConfig.uniform(kind, ndim) for s in specs}),
            specs,
            grid,
            dtype,
        )

    return _compile


@pytest.fixture
def bound_scalar_plan():
    """Factory: ``bound, state = bound_scalar_plan(dims, kind="periodic")``.

    ``IMEXIntegrator`` / ``ImexFDStrategy`` require a field-bound
    ``BoundBoundaryPlan`` for their scalar ``phis`` solve field (there is no
    ``bc="periodic"|"neumann"`` string path). This compiles a uniform plan on a
    unit-spacing grid whose shape equals ``dims`` (2-D or 3-D), binds it to a
    fresh scalar field and returns ``(bound, state)``. Taichi is imported at
    call time, so tests that re-``ti.init`` per case get fields in the live
    program.
    """

    def _bind(dims, kind: str = "periodic", *, dtype=None):
        import taichi as ti

        from tipf.bcs.runtime import BoundaryPlan
        from tipf.bcs.schema import BCConfig, FieldBCConfig
        from tipf.grid import grid_2D, grid_3D
        from tipf.Models.registry import BoundaryFieldSpec

        dims = tuple(int(d) for d in dims)
        if len(dims) not in (2, 3):
            raise ValueError(f"bound_scalar_plan supports 2-D/3-D dims; got {dims}.")
        dtype = ti.f64 if dtype is None else dtype
        grid = (grid_2D if len(dims) == 2 else grid_3D)(
            {
                "space_step": 1.0,
                "length_factor": 1.0,
                "physical_domain": tuple(float(n - 1) for n in dims),
                "stencil": 3,
            }
        )
        assert tuple(grid.d_size) == dims
        plan = BoundaryPlan.compile(
            BCConfig(fields={"phis": FieldBCConfig.uniform(kind, len(dims))}),
            (BoundaryFieldSpec("phis", 1),),
            grid,
            dtype,
        )
        state = ti.field(dtype=dtype, shape=dims)
        return plan.bind({"phis": state}), state

    return _bind


# ---------------------------------------------------------------------------
# Minimal config dictionary matching the Case YAML shape
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_config_dict():
    """Return the smallest valid config dictionary for a 2-D, 3-phase,
    1-species simulation on a tiny 12x6 grid (enough for stencil-3)."""
    return {
        "time_step": 1.0e-9,
        "number_of_steps": 10,
        "showFrameFrequency": 5,
        "space_step": 1.0e-9,
        "physical_domain": (12.0e-9, 6.0e-9),
        "number_of_cells_in_the_interface": 4,
        "dimensions": 2,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": 1.0,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 100,
        "Newton_norm_tolarence": 1.0e-6,  # upstream typo: legacy YAML key
        "Newton_res_tolarence": 1.0e-6,  # upstream typo: legacy YAML key
        "stencil": 3,
        "Initialization_case": "CASE_2",
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "test_case",
        "load_simulation": False,
    }


@pytest.fixture
def minimal_3d_config_dict(minimal_config_dict):
    """3-D variant — 6x6x6 grid."""
    d = dict(minimal_config_dict)
    d["dimensions"] = 3
    d["physical_domain"] = (6.0e-9, 6.0e-9, 6.0e-9)
    return d

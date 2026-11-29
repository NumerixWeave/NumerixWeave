"""The SwiftVoce carrier emitted by MechDSL's ``mechdsl-lawgen`` equals the committed
``ticonstit.generated.plasticity.swift_voce`` carrier and, at K=0, ``VoceHardeningModel``
(rtol=1e-10); regeneration is byte-deterministic and stamps the committed source hash.

The emitter runs as a subprocess in MechDSL's own environment, so this module imports
neither ``mechdsl`` nor ``sympy``. It skips when the MechDSL checkout (``MECHDSL_ROOT``,
default: a ``MechDSL`` checkout next to this repository) or its CLI is unavailable.
see lesson L046

The emitted carrier reads its saturation magnitude from ``Q`` and has neutral rate and
thermal factors (H = Q = 1, dH = dQ = 0); the committed carrier and Voce read ``Q_inf``.
The comparisons therefore pass the same saturation under each class's key, build the
reference without rate/thermal parameters, and neutralise Voce with ``m = alpha = 0``.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Locate the MechDSL checkout that owns the emitter.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[5]
_MECHDSL_ROOT = Path(os.environ.get("MECHDSL_ROOT", _REPO_ROOT.parent / "MechDSL"))
_LAW_YAML = _MECHDSL_ROOT / "laws" / "plasticity" / "swift_voce.yaml"

# f64 reference tolerance (repo convention for a ti.f64 golden).
_RTOL = 1e-10

_REF_MANIFEST = _REPO_ROOT / "libs/ticonstit/src/ticonstit/generated/_manifest.json"


def _uv_available() -> bool:
    return shutil.which("uv") is not None


def _mechdsl_cli_available() -> tuple[bool, str]:
    """Return whether MechDSL's installed environment exposes its generator CLI.

    ``--no-sync`` intentionally avoids changing a sibling checkout while this
    optional equivalence test is merely being collected.
    """
    try:
        result = subprocess.run(
            [
                "uv",
                "run",
                "--project",
                str(_MECHDSL_ROOT),
                "--no-sync",
                "mechdsl-lawgen",
                "--help",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode == 0:
        return True, ""
    return False, result.stderr.strip() or result.stdout.strip()


_SKIP_REASON = None
if not _MECHDSL_ROOT.is_dir():
    _SKIP_REASON = f"MechDSL checkout not found at {_MECHDSL_ROOT}"
elif not _LAW_YAML.is_file():
    _SKIP_REASON = f"swift_voce.yaml not found at {_LAW_YAML}"
elif not _uv_available():
    _SKIP_REASON = "`uv` launcher not on PATH (needed to invoke mechdsl-lawgen)"
else:
    _cli_available, _cli_detail = _mechdsl_cli_available()
    if not _cli_available:
        _SKIP_REASON = (
            "mechdsl-lawgen is unavailable in the MechDSL environment; "
            "run `uv sync` in that checkout to enable this optional equivalence gate"
            + (f" ({_cli_detail})" if _cli_detail else "")
        )

# Module-level skip guard: if MechDSL/CLI is unavailable, skip the whole module
# rather than hard-failing (NumerixWeave CI without a MechDSL sibling checkout).
pytestmark = pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")


# ---------------------------------------------------------------------------
# Emit the candidate via the MechDSL CLI (subprocess -> MechDSL's own venv).
# ---------------------------------------------------------------------------
def _compile_into(out_dir: Path) -> subprocess.CompletedProcess:
    """Run ``mechdsl-lawgen compile`` for swift_voce.yaml into ``out_dir`` (MechDSL's venv)."""
    return subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(_MECHDSL_ROOT),
            "mechdsl-lawgen",
            "compile",
            str(_LAW_YAML),
            "--target",
            "ticonstit",
            "--out",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def emitted_dir(tmp_path_factory):
    """Regenerate the emitted SwiftVoce carrier into a fresh tmp dir once.

    Returns the output directory containing ``plasticity/swift_voce.py`` and
    ``_manifest.json``. Regenerating here also naturally exercises determinism
    (the determinism test compiles a *second* time and byte-compares).
    """
    out_dir = tmp_path_factory.mktemp("emitted_swift_voce")
    _compile_into(out_dir)
    return out_dir


@pytest.fixture(scope="module")
def EmittedSwiftVoce(emitted_dir):
    """Import the emitted ``SwiftVoce`` class from the regenerated file.

    Loaded by file path under a UNIQUE module name so it never collides with the
    installed reference ``ticonstit.generated.plasticity.swift_voce``.
    """
    emitted_path = emitted_dir / "plasticity" / "swift_voce.py"
    assert emitted_path.is_file(), f"emitter did not produce {emitted_path}"

    mod_name = "_emitted_swift_voce_candidate"
    spec = importlib.util.spec_from_file_location(mod_name, emitted_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module.SwiftVoce


# ---------------------------------------------------------------------------
# Shared numeric material values + the two param dicts (Q vs Q_inf divergence).
# ---------------------------------------------------------------------------
# One saturation magnitude, written under the correct key for each class.
_SIGMA0 = 200.0e6
_SATURATION = 150.0e6  # the shared numeric value ("Q" for emitted, "Q_inf" for ref)
_B = 12.0
_K = 300.0e6
_N = 0.3
_P0 = 1.0e-4

# Emitted SwiftVoce reads "Q" and REQUIRES sigma0/Q/b/K/n/p0 (no defaults).
_EMITTED_PARAMS = {
    "sigma0": _SIGMA0,
    "Q": _SATURATION,
    "b": _B,
    "K": _K,
    "n": _N,
    "p0": _P0,
}

# Reference SwiftVoce reads "Q_inf"; rate/thermal params OMITTED so its
# get_H/get_Q fall back to the neutral constants the emitted law hard-codes.
_REF_PARAMS = {
    "sigma0": _SIGMA0,
    "Q_inf": _SATURATION,
    "b": _B,
    "K": _K,
    "n": _N,
    "p0": _P0,
}

# N=20 physical sample points: peeq >= 0 (accumulated plastic strain). Start
# strictly above 0 so the Swift base (peeq + p0) is comfortably positive on both
# classes and the pow-base guard is never exercised (the substantive comparison
# is the hardening curve, not the out-of-domain floor).
_N_SAMPLES = 20
_PEEQ_GRID = np.linspace(1.0e-4, 1.0, _N_SAMPLES)

# Neutral rate/thermal probe scalars. The emitted H/Q are constant in edot/T, and
# the reference (rate-independent / isothermal) H/Q likewise, so any finite value
# works; use a non-trivial pair to be sure the neutral constants really ignore it.
_EDOT_PROBE = 2.5e-2
_T_PROBE = 350.0

_COMPONENT_NAMES = ("R", "rate(H)", "thermal(Q)", "dR", "drate(dH)", "dthermal(dQ)")


def _eval_grid(model, peeq_grid, edot, T):
    """Return an ``(N, 6)`` numpy array of eval_components outputs over the grid.

    Columns follow the ``eval_components`` tuple order:
    ``(R, rate, thermal, dR, drate, dthermal)``. ``ti`` is imported lazily so the
    module imports without Taichi (the skip guard / conftest own availability).
    """
    import taichi as ti

    peeq = np.ascontiguousarray(peeq_grid, dtype=np.float64)
    n = peeq.shape[0]

    peeq_field = ti.field(ti.f64, shape=n)
    peeq_field.from_numpy(peeq)
    out = ti.field(ti.f64, shape=(n, 6))

    @ti.kernel
    def _kernel(
        m: ti.template(),
        pf: ti.template(),
        o: ti.template(),
        count: ti.i32,
        edot_v: ti.f64,
        T_v: ti.f64,
    ):
        for i in range(count):
            R, rate, thermal, dR, drate, dthermal = m.eval_components(pf[i], edot_v, T_v, 1.0)
            o[i, 0] = R
            o[i, 1] = rate
            o[i, 2] = thermal
            o[i, 3] = dR
            o[i, 4] = drate
            o[i, 5] = dthermal

    _kernel(model, peeq_field, out, n, float(edot), float(T))
    return out.to_numpy()


def _assert_all_components(cand_vals, ref_vals, context):
    for col, name in enumerate(_COMPONENT_NAMES):
        c = cand_vals[:, col]
        r = ref_vals[:, col]
        np.testing.assert_allclose(
            c,
            r,
            rtol=_RTOL,
            err_msg=(
                f"[{context}] emitted component {name!r} diverged from reference "
                f"beyond rtol={_RTOL}"
            ),
        )


@pytest.mark.slow
def test_emitted_matches_committed_swift_voce(EmittedSwiftVoce, skip_if_no_taichi):
    from ticonstit.generated.plasticity.swift_voce import SwiftVoce as RefSwiftVoce

    emitted = EmittedSwiftVoce(dict(_EMITTED_PARAMS))
    reference = RefSwiftVoce(dict(_REF_PARAMS))
    _assert_all_components(
        _eval_grid(emitted, _PEEQ_GRID, _EDOT_PROBE, _T_PROBE),
        _eval_grid(reference, _PEEQ_GRID, _EDOT_PROBE, _T_PROBE),
        context="emitted-vs-committed",
    )


@pytest.mark.slow
def test_emitted_k0_matches_voce(EmittedSwiftVoce, skip_if_no_taichi):
    from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

    emitted = EmittedSwiftVoce({**_EMITTED_PARAMS, "K": 0.0})
    voce = VoceHardeningModel(
        {
            "sigma0": _SIGMA0,
            "Q_inf": _SATURATION,
            "b": _B,
            # m = alpha = 0 collapses Voce's rate/thermal factors to (1, 0, 1, 0).
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": _T_PROBE,
        }
    )
    _assert_all_components(
        _eval_grid(emitted, _PEEQ_GRID, _EDOT_PROBE, _T_PROBE),
        _eval_grid(voce, _PEEQ_GRID, _EDOT_PROBE, _T_PROBE),
        context="emittedK0-vs-Voce",
    )


def _manifest_hash(out_dir: Path) -> str:
    laws = json.loads((out_dir / "_manifest.json").read_text())["laws"]
    assert len(laws) == 1, f"expected exactly one law entry, got {len(laws)}"
    return laws[0]["source_hash"]


def test_regeneration_is_byte_identical(tmp_path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    _compile_into(out1)
    _compile_into(out2)
    carrier1 = (out1 / "plasticity" / "swift_voce.py").read_bytes()
    carrier2 = (out2 / "plasticity" / "swift_voce.py").read_bytes()
    assert carrier1 == carrier2, "emitted swift_voce.py not byte-identical across runs"
    assert _manifest_hash(out1) == _manifest_hash(out2)


def test_emitted_hash_equals_committed_manifest(emitted_dir):
    committed = {
        e["source"]: e["source_hash"] for e in json.loads(_REF_MANIFEST.read_text())["laws"]
    }
    assert _manifest_hash(emitted_dir) == committed["swift_voce.py"]

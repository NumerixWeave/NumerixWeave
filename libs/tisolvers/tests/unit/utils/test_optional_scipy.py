"""SciPy is an optional extra: tisolvers imports without it, and the features that
need it fail with an ``ImportError`` that names ``nw-tisolvers[scipy]``."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap

import pytest

from tisolvers._optional import require_scipy

_HINT = "nw-tisolvers[scipy]"


def _hide_scipy(monkeypatch, *submodules: str) -> None:
    """Make ``import scipy`` (and the given submodules) raise ModuleNotFoundError."""
    for name in ("scipy", *submodules):
        monkeypatch.setitem(sys.modules, name, None)


def test_require_scipy_names_feature_and_extra_when_missing(monkeypatch):
    _hide_scipy(monkeypatch, "scipy.sparse")
    with pytest.raises(ImportError) as excinfo:
        require_scipy("scipy.sparse", "SomeFeature")
    message = str(excinfo.value)
    assert "SomeFeature" in message
    assert _HINT in message


def test_require_scipy_returns_module_when_present():
    pytest.importorskip("scipy")
    sparse = require_scipy("scipy.sparse", "SomeFeature")
    assert hasattr(sparse, "csr_matrix")


def test_sparse_a1_assemble_without_scipy_raises_install_hint(monkeypatch):
    from tisolvers.linear.p_a1_assembly import SparseA1Operator

    _hide_scipy(monkeypatch, "scipy.sparse")
    # SciPy is required before any instance state is touched.
    operator = object.__new__(SparseA1Operator)
    with pytest.raises(ImportError, match=r"SparseA1Operator\.assemble.*nw-tisolvers\[scipy\]"):
        operator.assemble()


def test_lbfgsb_reference_import_without_scipy_raises_install_hint(monkeypatch):
    _hide_scipy(monkeypatch, "scipy.optimize")
    monkeypatch.delitem(sys.modules, "tisolvers.nonlinear.lbfgsb_reference", raising=False)
    with pytest.raises(ImportError, match=r"lbfgsb_reference.*nw-tisolvers\[scipy\]"):
        importlib.import_module("tisolvers.nonlinear.lbfgsb_reference")


def test_import_tisolvers_works_without_scipy():
    # A fresh interpreter, so no earlier test has already imported scipy.
    code = textwrap.dedent(
        """
        import sys
        sys.modules["scipy"] = None
        import tisolvers
        import tisolvers.linear
        import tisolvers.nonlinear
        assert sys.modules["scipy"] is None
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")

"""Positive and negative control of the offline-cache hit helper on a Yld2004 kernel.

Passed as a field row (the criterion's parameter payload), the coefficients are not
part of the kernel, so a coefficient change reuses the compiled ``value_grad`` kernel;
passed as a kernel constant, the same change compiles exactly one new kernel.
"""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row
from _helpers.offline_cache import assert_offline_cache_hit

from ticonstit.criteria import Yld2004Criterion, Yld2004Params, make_criterion_param_field

pytestmark = pytest.mark.slow

_GOLDEN_PATH = Path(__file__).resolve().parents[5] / "tests/oracles/data/yld2004_goldens.npz"
with np.load(_GOLDEN_PATH, allow_pickle=False) as _golden:
    _EXPONENT = float(_golden["parameters"][0])
    _COEFFICIENTS = tuple(float(value) for value in _golden["source_coefficients"].flat)
_STRESS = np.random.default_rng(1).normal(0.0, 100.0, (8, 6))


def _yld2004_value_grad(field_row):
    def build_and_run(scale):
        coefficients = tuple(scale * c for c in _COEFFICIENTS)
        criterion = Yld2004Criterion(Yld2004Params(_EXPONENT, coefficients), ti.f64)
        row = make_criterion_param_field(criterion, ti.f64)
        sigma = ti.Vector.field(6, ti.f64, shape=len(_STRESS))
        out = ti.field(ti.f64, shape=len(_STRESS))

        @ti.kernel
        def value_grad():
            for i in range(len(_STRESS)):
                q = ti.cast(0.0, ti.f64)
                n = ti.Vector.zero(ti.f64, 6)
                if ti.static(field_row):
                    q, n, _q_alpha = criterion.value_grad(sigma[i], 0.0, row[None])
                else:
                    q, n, _q_alpha = criterion.value_grad(sigma[i], 0.0, criterion_row(criterion))
                out[i] = q + n.sum()

        sigma.from_numpy(_STRESS)
        value_grad()
        return out.to_numpy()

    return build_and_run


def test_field_row_coefficient_change_reuses_the_compiled_kernel(tmp_path):
    assert_offline_cache_hit(_yld2004_value_grad(True), 1.0, 1.01, tmp_path)


def test_constant_row_coefficient_change_compiles_one_new_kernel(tmp_path):
    _out_a, _out_b, added = assert_offline_cache_hit(
        _yld2004_value_grad(False), 1.0, 1.01, tmp_path, expect_hit=False
    )
    assert len(added) == 1, sorted(map(str, added))

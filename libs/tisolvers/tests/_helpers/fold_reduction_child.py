"""Child process for the fold-reduction characterization (one ``ti.init`` per run).

Run as ``python fold_reduction_child.py <fast_math 0|1>``; prints one JSON line.
Fast math is fixed at ``ti.init``, so the strict and fast settings each need
their own process. The parent is
``tests/unit/utils/test_reductions.py``.

Every row is one library reduction on one adversarial input, with the value the
kernel returned and three host references over the same order: ``fsum``
(correctly rounded), ``naive`` (plain sequential f64) and ``compensated`` (the
algorithm the kernel states: sequential Kahan for the partial-bank folds,
Neumaier two-level for ``SignedCompensatedReduction``).
"""

import gc
import json
import math
import os
import sys

import numpy as np

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

BIG = 2.0**54
TAIL = 2.0**-54

FAMILIES = ("tail", "tenths", "cancel", "alt")


def family(name, count):
    """``count`` terms of one adversarial family."""
    terms = np.empty(count)
    if name == "tail":  # [1, 2^-54 x (count-1)]: naive drops every tail term
        terms[:] = TAIL
        terms[0] = 1.0
    elif name == "tenths":
        terms[:] = 0.1
    elif name == "cancel":  # [B, 1 x ., -B, 1 x .] with B = 2^54
        terms[:] = 1.0
        terms[0], terms[count // 2] = BIG, -BIG
    elif name == "alt":  # [1, 1e100, 1, -1e100]: Kahan fails, Neumaier is exact
        terms[:] = 1.0
        terms[1::4] = 1.0e100
        terms[3::4] = -1.0e100
    else:
        raise ValueError(name)
    return terms


def kahan_fold(values):
    total = correction = 0.0
    for value in values:
        y = float(value) - correction
        update = total + y
        correction = (update - total) - y
        total = update
    return total


def naive_fold(values):
    total = 0.0
    for value in values:
        total = total + float(value)
    return total


def neumaier_step(total, correction, value):
    updated = total + value
    if abs(total) >= abs(value):
        correction += (total - updated) + value
    else:
        correction += (value - updated) + total
    return updated, correction


def neumaier_two_level(terms, group_size):
    """Mirror ``SignedCompensatedReduction``: groups, then a fold of (high, low) pairs."""
    highs, lows = [], []
    for start in range(0, len(terms), group_size):
        total = correction = 0.0
        for value in terms[start : start + group_size]:
            total, correction = neumaier_step(total, correction, float(value))
        highs.append(total)
        lows.append(correction)
    total = correction = 0.0
    for high, low in zip(highs, lows, strict=True):
        for value in (high, low):
            total, correction = neumaier_step(total, correction, value)
    return total + correction


def ulps(value, reference):
    if value == reference:
        return 0.0
    return float(abs(value - reference) / np.spacing(abs(reference) or 1.0))


def row(kernel, case, fam, value, terms, compensated):
    fsum = math.fsum(terms.tolist())
    naive = naive_fold(terms)
    value = float(value)
    return {
        "kernel": kernel,
        "case": case,
        "family": fam,
        "value": value,
        "ref_fsum": fsum,
        "ref_naive": naive,
        "ref_compensated": compensated,
        "ulps_vs_fsum": ulps(value, fsum),
        "naive_ulps_vs_fsum": ulps(naive, fsum),
        "compensated_ulps_vs_fsum": ulps(compensated, fsum),
        "equals_compensated": value == compensated,
        "equals_naive": value == naive,
    }


def run(fast_math):
    import taichi as ti

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=bool(fast_math), **_TI_CACHE)
    from tisolvers.linear import FGMRESSolver, LayoutSpec
    from tisolvers.utils import EnergyVectorSpace, TaichiEnergyBlockVector
    from tisolvers.utils.signed_reduction import SignedCompensatedReduction

    rows = []

    # ---- utils.partials: _reduce_lane and _reduce_lanes_into, and linear.fgmres._finish_column
    # Element counts pick the bank size P: 1000 -> 64 slots, 70000 -> 128 slots.
    for elements in (1000, 70000):
        solver = FGMRESSolver(LayoutSpec.scalar(1, (elements,)), restart=4)
        count = solver._num_partials
        stride = solver._partial_stride
        case = f"P={count}"
        lanes = solver._partial_lanes
        assert lanes >= len(FAMILIES)
        bank = np.zeros((lanes, count * stride))
        banks = {}
        for lane, fam in enumerate(FAMILIES):
            banks[fam] = family(fam, count)
            bank[lane, ::stride] = banks[fam]
        solver.acc_partials.from_numpy(bank)

        out = ti.field(ti.f64, shape=())
        comp = ti.field(ti.f64, shape=())
        for lane, fam in enumerate(FAMILIES):
            solver._reduce_lane(out, comp, lane)
            rows.append(
                row(
                    "partials._reduce_lane",
                    case,
                    fam,
                    out[None],
                    banks[fam],
                    kahan_fold(banks[fam]),
                )
            )

        many = ti.field(ti.f64, shape=len(FAMILIES))
        solver._reduce_lanes_into(many, len(FAMILIES))
        for lane, fam in enumerate(FAMILIES):
            rows.append(
                row(
                    "partials._reduce_lanes_into",
                    case,
                    fam,
                    many[lane],
                    banks[fam],
                    kahan_fold(banks[fam]),
                )
            )

        # _finish_column folds lane 0 only; active = 0 skips the small QR update.
        for fam in FAMILIES:
            bank = np.zeros((lanes, count * stride))
            bank[0, ::stride] = banks[fam]
            solver.acc_partials.from_numpy(bank)
            solver.active[None] = 0
            solver._finish_column(0)
            rows.append(
                row(
                    "fgmres._finish_column",
                    case,
                    fam,
                    solver.norm_acc[None],
                    banks[fam],
                    kahan_fold(banks[fam]),
                )
            )

    # ---- utils.energy_block_ti.TaichiEnergyBlockVector._fold_sum
    for elements in (1000, 70000):
        weights = ti.field(ti.f64, shape=(elements,))
        weights.fill(1.0)
        vector = TaichiEnergyBlockVector(
            ti.Matrix.field(3, 3, ti.f64, shape=(elements,)),
            ti.field(ti.f64, shape=(elements,)),
            weights,
            space=EnergyVectorSpace(
                layout_id="characterization",
                metric_id="volume_weighted_frobenius_rms_v1",
                voxel_weights_id="characterization-weights",
                tensor_convention="symmetric_tensor_3x3",
                strain_scale=1.0,
                energy_density_scale=1.0,
            ),
            projector=lambda out, value: None,
        )
        count = vector._num_partials
        stride = vector._partial_stride
        for lane, fam in enumerate(FAMILIES[:3]):
            terms = family(fam, count)
            bank = np.zeros((3, count * stride))
            bank[lane, ::stride] = terms
            vector._partials.from_numpy(bank)
            vector._fold_sum(lane)
            rows.append(
                row(
                    "energy_block_ti._fold_sum",
                    f"P={count}",
                    fam,
                    vector._scalar[None],
                    terms,
                    kahan_fold(terms),
                )
            )

    # ---- utils.signed_reduction.SignedCompensatedReduction
    # 677 = 5 * 128 + 37 exercises the ``index < n`` tail group; 2049 mirrors the
    # existing cancellation test; group_size 16 exercises many groups.
    for length, group_size in ((677, 128), (2049, 128), (333, 16)):
        reducer = SignedCompensatedReduction(length, group_size=group_size)
        out = ti.field(ti.f64, shape=())
        for fam in FAMILIES:
            terms = family(fam, length)
            reducer.terms.from_numpy(terms)
            reducer.reduce_into(out)
            rows.append(
                row(
                    "signed_reduction.SignedCompensatedReduction",
                    f"n={length},group={group_size}",
                    fam,
                    out[None],
                    terms,
                    neumaier_two_level(terms, group_size),
                )
            )

    return {
        "fast_math": bool(fast_math),
        "taichi": ".".join(str(part) for part in ti.__version__),
        "rows": rows,
    }


def run_both():
    """Run the strict and the fast-math child; returns ``{"strict": ..., "fast_math": ...}``."""
    import os
    import subprocess
    from pathlib import Path

    import tisolvers

    env = dict(os.environ)
    env.pop("TI_ARCH", None)
    src = str(Path(tisolvers.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))
    results = {}
    for name, flag in (("strict", "0"), ("fast_math", "1")):
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), flag],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        results[name] = json.loads(done.stdout.strip().splitlines()[-1])
    return results


def main(argv):
    if argv and argv[0] == "--evidence":
        import platform
        from pathlib import Path

        report = {
            "description": (
                "Fold reductions (utils.partials, energy_block_ti._fold_sum, "
                "fgmres._finish_column, signed_reduction) on adversarial inputs, "
                "strict vs Taichi fast_math, before the shared-reductions migration. "
                "Strict rows equal the compensated emulation; fast_math rows are measured, "
                "not asserted."
            ),
            "machine": platform.platform(),
            "results": run_both(),
        }
        Path(argv[1]).write_text(json.dumps(report, indent=2) + "\n")
        return 0
    print(json.dumps(run(int(argv[0]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

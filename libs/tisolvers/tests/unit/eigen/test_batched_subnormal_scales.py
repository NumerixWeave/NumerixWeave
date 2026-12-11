"""Batched eigen scales: a non-zero subnormal scale is handled the same way on every thread.

Taichi's CPU runtime sets flush-to-zero on the ``ti.init`` thread, and Linux
arm64 worker threads inherit it while macOS arm64 ones do not. A float
``max |x|`` scale therefore saw a subnormal column as zero on one platform and
divided by it on the other. The scales now come from the value bits. A
non-zero subnormal column or projected-matrix scale takes the site's error
status everywhere; a subnormal certificate scale counts as zero, as in the
single-vector certificate, and is not an error.

Every value is built from its bit pattern, never from a float literal or host
float arithmetic: after ``ti.init`` the host thread may itself flush, so
``1e-310`` would parse as zero.
"""

import contextlib
import ctypes
import ctypes.util
import platform
import sys

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen import BatchedLOBPCGSolver, BatchedProjectedJacobi, LOBPCGSolver

pytestmark = pytest.mark.unit

SIGN = 0x8000_0000_0000_0000
ONE = 0x3FF0_0000_0000_0000
SMALLEST_NORMAL = 0x0010_0000_0000_0000
REFUSED = {
    "smallest_subnormal": 0x0000_0000_0000_0001,
    "two_pow_minus_1030": 0x0000_1000_0000_0000,
    "two_pow_minus_1024": 0x0004_0000_0000_0000,  # reciprocal overflows
    "largest_subnormal": 0x000F_FFFF_FFFF_FFFF,
}
N = 300  # two 256-entry chunks, so the chunk maxima are folded


def _put(field, bits):
    field.from_numpy(np.ascontiguousarray(bits, dtype=np.uint64).view(np.float64))


def _bits(field):
    return field.to_numpy().view(np.uint64)


def _compress_first_column(columns):
    """Compress column 0 of ``S`` for each field; ``columns[f]`` is ``{row: bits}``."""
    solver = BatchedLOBPCGSolver(N, len(columns), block_size=1, maxiter=0)
    s = np.zeros((len(columns), N, solver.c), dtype=np.uint64)
    for f, entries in enumerate(columns):
        for row, bits in entries.items():
            s[f, row, 0] = bits
    _put(solver.S, s)
    solver.status.from_numpy(np.zeros(len(columns), dtype=np.int32))
    solver._compress(1)
    return solver


@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_column_scale_sets_status_4_and_leaves_the_neighbour(name):
    """The scale is the largest magnitude whatever its sign, folded across chunks."""
    bits = REFUSED[name]
    solver = _compress_first_column(
        [{3: bits >> 1, 270: bits | SIGN}, {5: ONE, 280: ONE | SIGN}],
    )
    assert solver.status.to_numpy().tolist() == [4, 0]
    assert solver.rank.to_numpy().tolist() == [0, 1]
    assert not _bits(solver.U)[0].any()
    assert not _bits(solver.T)[0].any()
    u = solver.U.to_numpy()[1, :, 0]
    assert u[5] == -u[280]
    assert u[5] == pytest.approx(np.sqrt(0.5), rel=1e-15)


def test_smallest_normal_column_scale_is_accepted():
    solver = _compress_first_column([{4: SMALLEST_NORMAL | SIGN, 8: 0x1}])
    assert solver.status.to_numpy().tolist() == [0]
    assert solver.rank.to_numpy().tolist() == [1]
    assert solver.U.to_numpy()[0, 4, 0] == -1.0
    # 1 / 2**-1022 = 2**1022, exactly.
    assert _bits(solver.T)[0, 0, 0] == np.uint64(0x7FD0_0000_0000_0000)


def test_signed_zero_column_is_a_zero_column_not_invalid():
    solver = _compress_first_column([dict.fromkeys(range(0, N, 3), SIGN)])
    assert solver.status.to_numpy().tolist() == [0]
    assert solver.rank.to_numpy().tolist() == [0]


def _diagonal(capacity, entries):
    m = np.zeros((capacity, capacity), dtype=np.uint64)
    for k, bits in enumerate(entries):
        m[k, k] = bits
    return m


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
@pytest.mark.parametrize("entry", ["solve_device", "solve_masked"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_projected_scale_is_status_3_and_leaves_the_neighbour(name, entry, local):
    bits = REFUSED[name]
    solver = BatchedProjectedJacobi(2, 4, local=local)
    matrix = np.stack(
        [
            _diagonal(4, [bits, bits | SIGN]),
            _diagonal(4, [0x4000_0000_0000_0000, ONE]),  # diag(2, 1)
        ]
    )
    _put(solver.matrix, matrix)
    order = ti.field(ti.i32, shape=2)
    order.from_numpy(np.full(2, 2, dtype=np.int32))
    if entry == "solve_device":
        solver.solve_device(order)
    else:
        active = ti.field(ti.i32, shape=2)
        active.from_numpy(np.ones(2, dtype=np.int32))
        solver.solve_masked(order, active)
    assert solver.status.to_numpy().tolist() == [3, 1]
    assert _bits(solver.asymmetry)[0] == 0
    assert solver.values.to_numpy()[1, :2].tolist() == [1.0, 2.0]


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
def test_smallest_normal_projected_scale_is_decomposed(local):
    solver = BatchedProjectedJacobi(1, 4, local=local)
    _put(solver.matrix, _diagonal(4, [SMALLEST_NORMAL, SMALLEST_NORMAL | SIGN])[None])
    order = ti.field(ti.i32, shape=1)
    order.from_numpy(np.full(1, 2, dtype=np.int32))
    solver.solve_device(order)
    assert solver.status.to_numpy().tolist() == [1]
    assert _bits(solver.values)[0, :2].tolist() == [SMALLEST_NORMAL | SIGN, SMALLEST_NORMAL]


def _certificate(columns, **tolerances):
    """Run the batched certificate on block column 0 with ``values = 0``, so ``R = A X``.

    ``columns[f]`` is ``(x, ax)``, each ``{row: bits}``.
    """
    solver = BatchedLOBPCGSolver(N, len(columns), block_size=1, maxiter=0, **tolerances)
    x = np.zeros((len(columns), N, 1), dtype=np.uint64)
    ax = np.zeros((len(columns), N, 1), dtype=np.uint64)
    for f, (x_entries, ax_entries) in enumerate(columns):
        for row, bits in x_entries.items():
            x[f, row, 0] = bits
        for row, bits in ax_entries.items():
            ax[f, row, 0] = bits
    _put(solver.X, x)
    _put(solver.AX, ax)
    _put(solver.values, np.zeros((len(columns), 1), dtype=np.uint64))
    solver.status.from_numpy(np.zeros(len(columns), dtype=np.int32))
    solver._certificate(False)
    return solver


@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_residual_scale_is_zero_and_not_an_error(name):
    """A residual and operator image below the normal range certify as a zero residual.

    The neighbour field has residual ``sqrt(2)`` and keeps its scales.
    """
    bits = REFUSED[name]
    unit = {0: ONE}
    solver = _certificate(
        [(unit, {3: bits >> 1, 270: bits | SIGN}), (unit, {5: ONE, 280: ONE | SIGN})],
    )
    scales = _bits(solver.cert_scales)
    assert scales[0, :, 0].tolist() == [0, 0, ONE]
    assert scales[1, :, 0].tolist() == [ONE, ONE, ONE]
    assert _bits(solver.residuals)[0, 0] == 0
    assert _bits(solver.normalized_residuals)[0, 0] == 0
    assert solver.converged.to_numpy()[:, 0].tolist() == [1, 0]
    assert solver.status.to_numpy().tolist() == [1, 0]
    assert solver.residuals.to_numpy()[1, 0] == np.sqrt(2.0)


@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_vector_scale_is_zero_and_never_converged(name):
    """``|x|`` below the normal range counts as a zero vector, which never converges."""
    bits = REFUSED[name]
    solver = _certificate([({3: bits >> 1, 270: bits | SIGN}, {})])
    assert _bits(solver.cert_scales)[0, :, 0].tolist() == [0, 0, 0]
    assert solver.converged.to_numpy()[0, 0] == 0
    assert solver.status.to_numpy().tolist() == [0]


def _assert_certificates_agree(name, variant):
    """Same residual, normalized residual, converged flag and status as ``LOBPCGSolver``.

    Both run with ``rtol=1e-8, atol=0`` (the single solver's defaults).
    """
    bits = REFUSED[name]
    tiny = {3: bits >> 1, 270: bits | SIGN}
    x, ax = ({0: ONE}, tiny) if variant == "residual" else (tiny, {})
    batched = _certificate([(x, ax)], rtol=1e-8, atol=0.0)
    single = LOBPCGSolver(N, 1, block_size=1, maxiter=0)
    xs = np.zeros((N, 1), dtype=np.uint64)
    axs = np.zeros((N, 1), dtype=np.uint64)
    for row, value in x.items():
        xs[row, 0] = value
    for row, value in ax.items():
        axs[row, 0] = value
    _put(single.X, xs)
    _put(single.AX, axs)
    _put(single.values, np.zeros(1, dtype=np.uint64))
    single.status[None] = 0
    single._residual_certificate(False, False)
    assert _bits(batched.residuals)[0, 0] == _bits(single.residuals)[0]
    assert _bits(batched.normalized_residuals)[0, 0] == _bits(single.normalized_residuals)[0]
    assert batched.converged[0, 0] == single.converged[0]
    assert batched.status[0] == single.status[None]


@pytest.mark.parametrize("variant", ["residual", "vector"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_batched_certificate_matches_the_single_vector_one(name, variant):
    _assert_certificates_agree(name, variant)


def _libc_fenv():
    """The C library exporting ``fegetenv``/``fesetenv``, or ``None``."""
    for name in ("m", "c"):
        path = ctypes.util.find_library(name)
        if path is None:
            continue
        lib = ctypes.CDLL(path)
        if hasattr(lib, "fegetenv") and hasattr(lib, "fesetenv"):
            return lib
    return None


@contextlib.contextmanager
def _host_flush_to_zero_cleared():
    """Clear flush-to-zero on the calling thread, restoring the saved environment after.

    ``ti.init`` sets it on this thread (FPCR.FZ on arm64, MXCSR.FTZ/DAZ on
    x86_64), and serial kernel code runs here. Clearing it gives serial code the
    IEEE behaviour CUDA has; parallel loops run on pool threads, which keep the
    mode they started with (they flush on Linux and not on macOS arm64).
    """
    lib = _libc_fenv()
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        # darwin fenv_t: { u64 fpsr; u64 fpcr; }, glibc: { u32 fpcr; u32 fpsr; }
        offset, width = (8, 8) if sys.platform == "darwin" else (0, 4)
        mask = 1 << 24
    elif machine in ("x86_64", "amd64"):
        # MXCSR: after the 28-byte x87 environment in glibc, after two u16 words on darwin.
        offset = 4 if sys.platform == "darwin" else 28
        width, mask = 4, (1 << 15) | (1 << 6)
    else:
        lib = None
    if lib is None:
        pytest.fail(f"cannot change the floating-point environment on {sys.platform}/{machine}")
    saved = (ctypes.c_uint8 * 64)()
    assert lib.fegetenv(ctypes.byref(saved)) == 0
    cleared = (ctypes.c_uint8 * 64).from_buffer_copy(saved)
    word = int.from_bytes(bytes(cleared[offset : offset + width]), "little") & ~mask
    cleared[offset : offset + width] = list(word.to_bytes(width, "little"))
    assert lib.fesetenv(ctypes.byref(cleared)) == 0
    try:
        yield
    finally:
        assert lib.fesetenv(ctypes.byref(saved)) == 0


@pytest.mark.parametrize("variant", ["residual", "vector"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_certificates_agree_without_flush_to_zero_on_the_host_thread(name, variant):
    """The agreement holds when serial kernel code keeps subnormals, as on CUDA."""
    with _host_flush_to_zero_cleared():
        _assert_certificates_agree(name, variant)


def test_smallest_normal_certificate_scale_is_kept():
    solver = _certificate([({0: ONE}, {3: SMALLEST_NORMAL | SIGN, 270: 0x1})])
    assert _bits(solver.cert_scales)[0, :, 0].tolist() == [SMALLEST_NORMAL, SMALLEST_NORMAL, ONE]
    assert _bits(solver.residuals)[0, 0] != 0


def test_nan_entry_stays_out_of_the_certificate_scale():
    """A NaN image entry sets status 4; the scale is the largest of the other entries."""
    two = 0x4000_0000_0000_0000
    solver = _certificate([({0: ONE}, {3: 0x7FF8_0000_0000_0000, 270: two | SIGN})])
    assert _bits(solver.cert_scales)[0, :, 0].tolist() == [two, two, ONE]
    assert solver.status.to_numpy().tolist() == [4]
    assert solver.converged.to_numpy()[0, 0] == 0

"""tools/ti_diagnostics: IR parsers on hand-made dumps, capture helpers, witness end-to-end."""

from __future__ import annotations

import signal
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ti_diagnostics import capture, ir_text, offload, stores
from tools.ti_diagnostics.__main__ import main
from tools.ti_diagnostics.witnesses import self_check

FIXTURES = Path(__file__).parent / "fixtures" / "ti_diagnostics"


# --- ir_text ---------------------------------------------------------------------------


def test_blocks_carry_stage_titles_and_group_simplify_passes_by_kernel():
    blocks = list(ir_text.iter_blocks(FIXTURES / "stores_stages.txt"))
    assert [(b.title, b.stage) for b in blocks] == [
        ("witness_c1_0", "Initial IR"),
        ("witness_c1_0.simplify", "die"),
        ("witness_c1_0", "Typechecked"),
        ("clean_c2_0", "Typechecked"),
    ]
    assert [b.kernel for b in blocks] == ["witness_c1_0"] * 3 + ["clean_c2_0"]
    assert [b.index for b in blocks] == [0, 1, 2, 3]


def test_blocks_without_stage_titles_are_attributed_to_question_mark():
    text = (FIXTURES / "stores_stages.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    bare = [line for line in text if "ir_printer" not in line]
    assert {b.title for b in ir_text.iter_blocks(bare)} == {"?"}


@pytest.mark.parametrize(
    "type_text,shape,elem",
    [
        ("f64", (), "f64"),
        ("i32", (), "i32"),
        ("[Tensor (3) f64]", (3,), "f64"),
        ("Tensor (3, 3) f64", (3, 3), "f64"),
        ("*[Tensor (81) f64]", (81,), "f64"),
    ],
)
def test_type_shape_and_element_type(type_text, shape, elem):
    assert ir_text.type_shape(type_text) == shape
    assert ir_text.element_type(type_text) == elem


# --- stores ----------------------------------------------------------------------------


def test_shape_mismatches_reported_casts_and_pointer_stores_not():
    res = stores.scan_dump(FIXTURES / "stores_stages.txt")
    w = res.kernels["witness_c1_0"]
    assert (w.stores, w.casts, w.blocks) == (7, 2, 1)
    texts = [t for _, _, t in w.mismatches]
    assert len(texts) == 3
    assert "value [Tensor (6) f64]" in texts[0] and "slot *f64" in texts[0]  # local, #909
    assert "global store" in texts[1]  # the L496 W1 shape: tensor into a field element
    assert "slot *[Tensor (3) f64]" in texts[2]  # two tensor shapes
    assert not any("$10 : local store" in t for t in texts)  # pointer-valued: ignored
    assert res.kernels["clean_c2_0"].mismatches == []
    assert len(res.mismatches) == 3


def test_same_shape_dtype_differences_are_casts_only():
    lines = [
        "  <*f64> $1 = alloca\n",
        "  <i32> $2 = const 1\n",
        "  <f64> $3 : local store [$1 <- $2]\n",
        "  <*[Tensor (3) f64]> $4 = alloca\n",
        "  <[Tensor (3) i32]> $5 = [$2, $2, $2]\n",
        "  $6 : local store [$4 <- $5]\n",
    ]
    rep = stores.store_report(lines)
    assert rep.stores == 2 and rep.mismatches == [] and len(rep.casts) == 2


def test_all_stages_reports_first_appearance():
    res = stores.scan_dump(FIXTURES / "stores_stages.txt", all_stages=True)
    w = res.kernels["witness_c1_0"]
    assert w.blocks == 3
    assert [s for s, _, _ in w.mismatches] == ["Initial IR"] + ["Typechecked"] * 3


def test_every_task_of_offload_to_executable_is_checked():
    # The mismatch is in task 0 only; the kernel's last printed block is task 1's.
    res = stores.scan_dump(FIXTURES / "stores_tasks.txt")
    k = res.kernels["two_task_c3_0"]
    assert k.blocks == 2
    assert len(k.mismatches) == 1 and k.mismatches[0][0] == "Bit struct stores optimized"


def test_stores_cli_exit_codes(tmp_path, capsys):
    assert main(["stores", str(FIXTURES / "stores_stages.txt")]) == 1
    clean = tmp_path / "clean.txt"
    clean.write_text(
        "kernel {\n  <*f64> $1 = alloca\n  <f64> $2 = const 0\n  $3 : local store [$1 <- $2]\n}\n"
    )
    assert main(["stores", str(clean)]) == 0
    empty = tmp_path / "empty.txt"
    empty.write_text("[Taichi] version 1.7.4\n")
    assert main(["stores", str(empty)]) == 2
    capsys.readouterr()


# --- offload ---------------------------------------------------------------------------


def test_post_offload_block_is_the_last_with_most_offloaded_tasks():
    sel = ir_text.select_post_offload(ir_text.iter_blocks(FIXTURES / "offload_layout.txt"))
    assert list(sel) == ["diag_c84_0"]
    assert sel["diag_c84_0"].stage == "Simplified III"
    assert sel["diag_c84_0"].n_offloaded == 2


def test_tensor_temporary_at_4_mod_8_is_flagged_and_attributed():
    (rep,) = offload.analyze_dump(FIXTURES / "offload_layout.txt")
    assert [(t.offset, t.type) for t in rep.layout] == [
        (0, "Tensor (2) f64"),
        (16, "i32"),
        (20, "Tensor (3, 3) f64"),
        (96, "f64"),
    ]
    assert [t.size for t in rep.layout] == [16, 4, 72, 8]
    (bad,) = rep.misaligned
    assert (bad.offset, bad.type) == (20, "Tensor (3, 3) f64")
    assert rep.users(bad) == ([0], [1])  # the load goes through a shift ptr
    assert [t.name for t in rep.tasks] == ["kernel_0_serial", "kernel_1_range_for"]
    assert rep.users(rep.layout[1]) == ([0], [1])
    text = offload.format_report(rep)
    assert "MISALIGNED (4 mod 8)" in text and "stored by tasks [0], loaded by tasks [1]" in text


def test_offload_cli_exit_codes_and_block_out(tmp_path, capsys):
    out = tmp_path / "block.txt"
    assert main(["offload", str(FIXTURES / "offload_layout.txt"), "--write-block", str(out)]) == 1
    assert "offset = 20 B" in out.read_text()
    assert main(["offload", str(FIXTURES / "stores_stages.txt")]) == 2
    capsys.readouterr()


# --- capture ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd,expected",
    [
        (["run.py", "a"], [sys.executable, "run.py", "a"]),
        (["python", "-m", "pytest", "t.py"], ["python", "-m", "pytest", "t.py", "-s"]),
        (["pytest", "t.py", "-k", "x"], ["pytest", "t.py", "-k", "x", "-s"]),
        (["pytest", "t.py", "-s"], ["pytest", "t.py", "-s"]),
        (["pytest", "t.py", "--capture=no"], ["pytest", "t.py", "--capture=no"]),
        (["python", "-c", "pass"], ["python", "-c", "pass"]),
    ],
)
def test_prepare_command(cmd, expected):
    assert capture.prepare_command(cmd) == expected


def test_capture_env_defaults():
    env = capture.build_env(cfg_off=True, arch="x64", extra={"TI_X": "1"}, base={})
    assert env == {
        "TI_PRINT_IR": "1",
        "TI_OFFLINE_CACHE": "0",
        "TI_NUM_COMPILE_THREADS": "1",
        "TI_LOG_LEVEL": "info",
        "PYTHONUNBUFFERED": "1",
        "TI_CFG_OPTIMIZATION": "0",
        "TI_ARCH": "x64",
        "TI_X": "1",
    }


@pytest.mark.parametrize(
    "inherited,expected",
    [("error", "info"), ("WARN", "info"), ("info", "info"), ("debug", "debug"), ("trace", "trace")],
)
def test_capture_env_ignores_caller_cache_and_quiet_log_level(inherited, expected):
    # A cluster job exports a quiet log level and a warm offline cache; the child must
    # still compile every kernel and print the info-level stage titles.
    base = {"TI_LOG_LEVEL": inherited, "TI_OFFLINE_CACHE": "1"}
    env = capture.build_env(base=base)
    assert env["TI_LOG_LEVEL"] == expected and env["TI_OFFLINE_CACHE"] == "0"
    assert capture.build_env(base=base, extra={"TI_LOG_LEVEL": "warn"})["TI_LOG_LEVEL"] == "warn"


def test_dump_summary_warns_on_empty_dump_and_overridden_env(tmp_path):
    dump = tmp_path / "d.txt"
    dump.write_text(
        "[W 10/26/26] Environment variable TI_OFFLINE_CACHE=0 overridden by ti.init "
        'argument "offline_cache"\n'
    )
    s = capture.summarize_dump(dump)
    assert (s.blocks, s.titles, s.overridden) == (0, 0, ["TI_OFFLINE_CACHE=0"])
    warnings = s.warnings()
    assert warnings[0].startswith("no kernel blocks") and "TI_OFFLINE_CACHE=0" in warnings[1]


def test_capture_merges_stdout_and_stderr_and_times_out(tmp_path):
    code = "import sys; print('out', flush=True); print('err', file=sys.stderr, flush=True)"
    res = capture.run_capture([sys.executable, "-c", code], tmp_path / "d.txt")
    assert res.returncode == 0 and res.exit_status == 0
    assert (tmp_path / "d.txt").read_text().split() == ["out", "err"]
    res = capture.run_capture(
        [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "t.txt", timeout=1
    )
    assert res.timed_out and res.exit_status == 124


# --- witnesses (compile tiny kernels on the CPU in a subprocess) -----------------------


@pytest.mark.parametrize("name", ["offload", "offload-nested"])
def test_offload_witness_end_to_end(tmp_path, name):
    chk = self_check(name, tmp_path / f"{name}.txt", timeout=120)
    assert chk.ok, chk.text
    (rep,) = offload.analyze_dump(tmp_path / f"{name}.txt", kernel="witness")
    if name == "offload":
        assert len(rep.tasks) == 4 and {t.type for t in rep.layout} == {"i32", "Tensor (81) f64"}
    else:
        assert rep.layout == []


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="the witness aborts the Linux Taichi 1.7.4 compile (SIGABRT); see lesson L494",
)
def test_stores_witness_end_to_end(tmp_path):
    chk = self_check("stores", tmp_path / "stores.txt", timeout=120)
    assert chk.capture.returncode != -signal.SIGABRT
    assert chk.ok, chk.text
    res = stores.scan_dump(tmp_path / "stores.txt")
    (bad,) = res.mismatches
    assert bad[0].startswith("reused_name_witness") and "value [Tensor (3) f64]" in bad[3]

"""``python -m ticonstit.user_law.check``: exit code and table on good and broken packages,
and the parts of its device checks that can be tested without a device."""

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from _helpers import law_packages as lp

from ticonstit.user_law import _check_device as device
from ticonstit.user_law import check
from ticonstit.user_law.packages import PackageLawSpec

ROOT = Path(__file__).resolve().parents[5]
TEMPLATE = ROOT / "examples" / "constit" / "05_law_package"


def _run(target, *folders, script=None, cwd=None):
    """The command, or a script, in a process outside the repository."""
    path = os.pathsep.join([*map(str, folders), *(os.path.abspath(p) for p in sys.path)])
    command = [script] if script else ["-m", "ticonstit.user_law.check", *target]
    return subprocess.run(
        [sys.executable, *map(str, command)],
        capture_output=True, text=True, cwd=cwd, env={**os.environ, "PYTHONPATH": path},
    )  # fmt: skip


def _failed(rows):
    return {row["check"] for row in rows if not row["ok"]}


# Static part: no device process may start


@pytest.fixture
def no_device(monkeypatch):
    def refuse(*args):
        raise AssertionError("a device process was started")

    monkeypatch.setattr(check, "_Child", refuse)


def test_static_problems_fail_the_command_and_are_shown(tmp_path, no_device, capsys):
    project = lp.write_project(tmp_path / "p")
    path = lp.root_of(project) / "spec/law.yaml"
    path.write_text("changed\n")
    assert check.main([str(project)]) == 1
    text = capsys.readouterr().out
    assert "1 problem(s)" in text and "file 'spec/law.yaml' has sha256" in text
    assert "not run" in text and "FAILED" in text


def test_elements_have_no_code_and_pass_on_their_static_check(no_device, capsys):
    assert check.main([str(lp.ELEMENT_PROJECT)]) == 0
    text = capsys.readouterr().out
    assert text.count(f"element/1: {check.NO_CODE}") == 2 and "FAILED" not in text
    assert text.splitlines()[-1] == "passed"


def test_a_refused_element_gets_no_row_beyond_its_static_check(tmp_path, no_device, capsys):
    project = tmp_path / "elements"
    shutil.copytree(lp.ELEMENT_PROJECT, project)
    table = lp.root_of(project) / "elements/hex8_table.json"
    data = json.loads(table.read_text("utf-8"))
    data["rules"]["stiffness"]["dN"][0][0][0] += 1.0e-6
    table.write_text(json.dumps(data))
    lp.edit_manifest(lp.root_of(project), lambda m: None)
    assert check.main([str(project)]) == 1
    text = capsys.readouterr().out
    assert "hex8_table: table.rules.stiffness.dN: dN[0][0][0]" in text
    assert text.count(f"element/1: {check.NO_CODE}") == 1


def test_the_list_names_usable_and_refused_elements(tmp_path, monkeypatch):
    project = tmp_path / "elements"
    shutil.copytree(lp.ELEMENT_PROJECT, project)
    table = lp.root_of(project) / "elements/wedge6.json"
    table.write_text(table.read_text("utf-8").replace('"cell": "wedge"', '"cell": "tet"'))
    lp.install_wheel(tmp_path / "site", project)
    lp.use_site(monkeypatch, tmp_path / "site")
    text = check.list_installed()
    assert "hex8_table: element, usable, nw-example-elements 0.1.0" in text
    assert "wedge6: element, refused, nw-example-elements 0.1.0" in text
    assert "sha256: file 'elements/wedge6.json' has sha256" in text


def test_a_missing_target_fails_with_a_message(tmp_path, no_device, capsys):
    assert check.main(["no-such-distribution"]) == 1
    assert "neither a folder nor an installed distribution" in capsys.readouterr().out
    assert check.main([str(tmp_path)]) == 1


def test_a_plain_name_means_the_distribution_before_a_folder(tmp_path, monkeypatch):
    lp.install_wheel(tmp_path / "site", lp.SWIFT_PROJECT)
    lp.use_site(monkeypatch, tmp_path / "site")
    monkeypatch.chdir(tmp_path)
    for name in ("nw-example-swift", "voce"):
        lp.write_project(tmp_path / name)

    def found(target):
        (package,) = check.find_packages(target)
        return package.distribution

    assert found("nw-example-swift") == "nw-example-swift"
    assert found("./nw-example-swift") == found(str(tmp_path / "nw-example-swift")) == "nw-test-law"
    assert found("voce") == "nw-test-law"  # no distribution of this name
    monkeypatch.chdir(tmp_path / "voce")
    assert found(".") == "nw-test-law"


def test_an_installed_distribution_is_checked_by_name(tmp_path, monkeypatch, no_device, capsys):
    lp.install_wheel(tmp_path, lp.ELEMENT_PROJECT)
    lp.use_site(monkeypatch, tmp_path)
    assert check.main(["NW_example.elements"]) == 0
    assert "nw-example-elements 0.1.0" in capsys.readouterr().out


def test_the_list_says_why_a_law_is_refused(tmp_path, monkeypatch, capsys):
    lp.install_wheel(tmp_path, lp.SWIFT_PROJECT)
    lp.install_wheel(tmp_path, lp.RESIDUAL_PROJECT)
    broken = lp.install_wheel(tmp_path, lp.write_project(tmp_path / "p"))
    (broken / "law.py").unlink()
    lp.use_site(monkeypatch, tmp_path)
    assert check.main(["--list"]) == 0
    text = capsys.readouterr().out
    assert "SwiftJ2: usable, nw-example-swift 0.1.0" in text
    assert "PackagedVoce: refused, nw-test-law 0.1.0" in text and "is missing" in text
    assert "J2SwiftResidual: usable, nw-example-residual 0.1.0" in text


# The numbers of the device part, with the radius evaluated by numpy


def _inputs(tmp_path, **changes):
    root = lp.root_of(lp.write_project(tmp_path / "p", **changes))
    item = json.loads((root / "nw_target.json").read_text())["items"][0]
    return device.Inputs(item, json.loads((root / "reference/law.json").read_text()))


def _numpy_radius(R, dR):
    return lambda p, rows: tuple(
        np.broadcast_to(f(np.asarray(p), *np.asarray(rows).T), np.shape(p)) for f in (R, dR)
    )


def _slope_rows(tmp_path, R, dR, device_R=None, p=None, **changes):
    """Rows of the comparison of ``dR``; ``R`` and ``dR`` also fill the reference file, with
    ``p`` as its points."""
    report = device.Report()
    inputs = _inputs(tmp_path, R=R, dR=dR, **changes)
    if p is not None:
        for case in inputs.cases:
            values = list(case["parameters"].values())
            case.update(p=p, R=R(p, *values) + 0.0 * p, dR=dR(p, *values) + 0.0 * p)
    device.check_slope(inputs, _numpy_radius(device_R or R, dR), report)
    return report.rows


REFERENCE_SLOPE = "dR against differences of R"
RANDOM_SLOPE = f"dR against differences, {device.N_SLOPE_ROWS} random parameters"
UNRESOLVED = "  points that differences resolve"


def test_the_slope_check_finds_a_wrong_derivative(tmp_path):
    R, dR = lp.VOCE["R"], lp.VOCE["dR"]
    assert not _failed(_slope_rows(tmp_path / "good", R, dR))

    def wrong(p, *v):
        return dR(p, *v) * (1.0 + 1.0e-5)

    assert _failed(_slope_rows(tmp_path / "bad", R, wrong)) == {REFERENCE_SLOPE, RANDOM_SLOPE}


def test_a_derivative_wrong_only_away_from_the_reference_parameters_is_found(tmp_path):
    """The reference values of ``b`` are 10 and 25; the law is wrong above 30."""

    def wrong(p, sigma0, Q, b):
        return lp.VOCE["dR"](p, sigma0, Q, b) * np.where(b > 30.0, 2.0, 1.0)

    rows = _slope_rows(tmp_path, lp.VOCE["R"], wrong)
    assert _failed(rows) == {RANDOM_SLOPE}
    assert "b = " in next(row["detail"] for row in rows if not row["ok"])


@pytest.mark.parametrize("seed", [device.SEED, 1, 2, 3])
def test_the_slope_check_leaves_out_kinks(tmp_path, monkeypatch, seed):
    """Points fall at any distance from the 40 kinks, also where several steps agree on a
    mean of two slopes."""
    monkeypatch.setattr(device, "SEED", seed)
    kinks = np.linspace(0.01, 1.9, 40)

    def R(p, sigma0, Q, b):
        return sigma0 + Q * sum(np.maximum(p - k, 0.0) / (i + 1) for i, k in enumerate(kinks))

    def dR(p, sigma0, Q, b):
        return Q * sum((p > k) / (i + 1.0) for i, k in enumerate(kinks))

    assert not _failed(_slope_rows(tmp_path, R, dR))


@pytest.mark.parametrize("seed", range(6))
def test_round_off_of_cancelling_terms_is_no_wrong_derivative(tmp_path, monkeypatch, seed):
    """Among random parameters ``K`` is up to 10^5 yield radii, so that ``R`` is a small
    difference of large terms whose round-off is far above an ulp of ``R``."""
    monkeypatch.setattr(device, "SEED", seed)
    changes = {**STEEP, "cases": [{"sigma0": 2.5e8, "Q": 6.0e8, "n": 0.25, "p0": 2.0e-3},
                                  {"sigma0": 1.0e8, "Q": 1.2e9, "n": 0.5, "p0": 1.0e-2}]}  # fmt: skip
    rows = _slope_rows(tmp_path, _swift, _swift_slope, p_max=10.0, **changes)
    assert not _failed(rows), rows


def test_points_that_round_off_rules_out_do_not_count(tmp_path):
    """Right laws whose reference points start so close to 0 that no step resolves ``dR``."""
    p = np.array([0.0, *np.geomspace(1.0e-11, 1.0e3, 700)])
    p[-1] = 1.0e3
    assert not _failed(_slope_rows(tmp_path, lp.VOCE["R"], lp.VOCE["dR"], p=p, p_max=1.0e3))


def test_a_slope_check_that_resolves_nothing_fails_and_says_what_to_change(tmp_path):
    def noisy(p, sigma0, Q, b):
        return lp.VOCE["R"](p, sigma0, Q, b) * (1.0 + 1.0e-6 * np.sin(1.0e9 * p))

    rows = _slope_rows(tmp_path / "a", lp.VOCE["R"], lp.VOCE["dR"], device_R=noisy)
    (first, second) = [row["detail"] for row in rows if row["check"] == UNRESOLVED]
    assert "at kinks or noise of R" in first and "Choose the reference points p" in first
    assert "Narrow the ranges of the parameters" in second
    p = np.array([0.0, *np.geomspace(1.0e-16, 1.0e-11, 300), 2.0])
    rows = _slope_rows(tmp_path / "b", lp.VOCE["R"], lp.VOCE["dR"], p=p)
    (row,) = [row for row in rows if not row["ok"]]
    assert row["check"] == UNRESOLVED and "too close to 0 or p_max" in row["detail"]


# R on a dense grid

LINE = {
    "parameters": lp.VOCE["parameters"][:2],
    "cases": [{"sigma0": 2.0e8, "Q": 1.0e9}, {"sigma0": 3.0e8, "Q": 2.0e9}],
}


def _line(p, s, H):
    return s + H * p


def _constant_slope(p, s, H):
    return H + 0.0 * p


def _rise_row(tmp_path, R, dR, **changes):
    report = device.Report()
    device.check_rise(_inputs(tmp_path, R=R, dR=dR, **changes), _numpy_radius(R, dR), report)
    (row,) = report.rows
    return row


@pytest.mark.parametrize(
    ("R", "dR", "message"),
    [
        (lambda p, s, H: _line(p, s, H) - (p > 1.7) * 0.06 * s, _constant_slope, "R falls between"),
        (lambda p, s, H: _line(p, s, H) + (p > 1.7) * 0.06 * s, _constant_slope, "does not rise as"),
        (lambda p, s, H: _line(p, s, H) * np.where((p > 1.995) & (p < 2.0), 1.5, 1.0),
         _constant_slope, "R falls between p = 2 and 2"),
        (_line, lambda p, s, H: H * np.where((p > 1.995) & (p < 2.0), 3.0, 1.0), "does not rise as"),
    ],
    ids=["drop", "upward jump", "R wrong near p_max", "dR wrong near p_max"],
)  # fmt: skip
def test_a_jump_of_R_or_a_narrow_error_is_found_on_the_grid(tmp_path, R, dR, message):
    row = _rise_row(tmp_path, R, dR, **LINE)
    assert not row["ok"] and message in row["detail"] and "cases[0]" in row["detail"]


WIDTH = 1.0e-6  # of a peak of dR between two points of the grid


def _peak(p, s, H):
    return s + H * WIDTH * (2.0 + np.arctan((p - 1.00013) / WIDTH))


def _peak_slope(p, s, H):
    return H / (1.0 + ((p - 1.00013) / WIDTH) ** 2)


def _swift(p, s, K, n, p0):
    return s + K * ((p + p0) ** n - p0**n)


def _swift_slope(p, s, K, n, p0):
    return K * n * (p + p0) ** (n - 1.0)


STEEP = {
    "parameters": [
        *lp.VOCE["parameters"][:2],
        {"name": "n", "units": "1", "min": 0.0, "min_open": True, "max": 1.0, "doc": "exponent"},
        {"name": "p0", "units": "1", "min": 1.0e-12, "doc": "strain shift"},
    ],
    "cases": [
        {"sigma0": 2.0e8, "Q": 5.0e8, "n": 0.1, "p0": 1.0e-8},
        {"sigma0": 1.0e8, "Q": 9.0e8, "n": 0.3, "p0": 1.0e-6},
    ],
}


@pytest.mark.parametrize(
    ("R", "dR", "changes"),
    [
        (_line, _constant_slope, {**LINE, "p_max": 1.0e6}),
        (lambda p, s, H: s + 0.0 * p, lambda p, s, H: 0.0 * p, LINE),
        (lambda p, s, H: s + H * np.maximum(p - 0.3, 0.0), lambda p, s, H: H * (p > 0.3), LINE),
        (_peak, _peak_slope, LINE),
        (_swift, _swift_slope, STEEP),
        (lp.VOCE["R"], lp.VOCE["dR"], {}),
    ],
    ids=["p_max 1e6", "perfect plasticity", "kink", "narrow peak of dR", "steep Swift", "Voce"],
)  # fmt: skip
def test_right_laws_rise_as_their_slope_says(tmp_path, R, dR, changes):
    row = _rise_row(tmp_path / "rise", R, dR, **changes)
    assert row["ok"], row["detail"]
    assert not _failed(_slope_rows(tmp_path / "slope", R, dR, **changes))


def test_random_parameters_cover_their_ranges(tmp_path):
    parameters = [
        {"name": "sigma0", "units": "Pa", "min": 0.0, "min_open": True, "doc": "open below"},
        {"name": "Q", "units": "Pa", "min": 0.0, "max": 1.0e9, "doc": "closed"},
        {"name": "b", "units": "1", "min": 1.0, "max": 50.0, "max_open": True, "doc": "open above"},
    ]
    inputs = _inputs(tmp_path, parameters=parameters, less_than=[["Q", "sigma0"]])
    rows = inputs.random_rows()
    sigma0, Q, b = rows.T
    assert rows.shape == (device.N_RANDOM, 3) and np.isfinite(rows).all()
    assert (sigma0 > 0.0).all() and sigma0.max() / sigma0.min() > 1.0e3
    assert (Q >= 0.0).all() and (Q <= 1.0e9).all() and (Q == 0.0).any()
    assert (b >= 1.0).all() and (b < 50.0).all() and (b == 1.0).any()
    assert (sigma0 > Q).all()
    p = inputs.random_strains()
    assert p.min() == 0.0 and p.max() == inputs.p_max


def test_a_falling_radius_inside_the_ranges_is_found(tmp_path):
    parameters = [
        {**p, "min": -1.0e8} if p["name"] == "Q" else p for p in lp.VOCE["parameters"]
    ]  # a range that allows softening
    inputs = _inputs(tmp_path, parameters=parameters)
    p, rows = inputs.random_strains(), inputs.random_rows()
    R, dR = _numpy_radius(lp.VOCE["R"], lp.VOCE["dR"])(p, rows)
    report = device.Report()
    device.check_random_radius(inputs, p, rows, R, dR, report)
    (row,) = report.rows
    assert not row["ok"] and "Q = -" in row["detail"]


# Processes


def _law(folder, **changes):
    """The law of a project, without the static check."""
    package = check.source_package(lp.write_project(folder, **changes))
    paths = [f for f in package.root.rglob("*") if f.is_file()]
    files = {f.relative_to(package.root).as_posix(): f.read_bytes() for f in paths}
    return PackageLawSpec(package, "PackagedVoce", files)


def _wait(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.2)
    return False


def _alive(pid):
    """Whether a process runs. An ended one whose parent is gone may stay as a zombie in a
    container, where nobody collects it."""
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True)
    return bool(state.stdout.strip()) and not state.stdout.strip().startswith("Z")


@pytest.mark.skipif(shutil.which("ps") is None, reason="needs ps to see the processes")
@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGKILL], ids=["SIGTERM", "SIGKILL"])
def test_no_device_process_outlives_a_stopped_check(tmp_path, number):
    """After SIGTERM the temporary folder is gone too; SIGKILL leaves no time for that."""
    code = """
import sys
from ticonstit.user_law import check
start = check._Child.__init__
def note(self, *a):
    start(self, *a)
    print("PID", self.process.pid, flush=True)
check._Child.__init__ = note
sys.exit(check.main(sys.argv[1:]))
"""
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    path = os.pathsep.join(map(os.path.abspath, sys.path))
    parent = subprocess.Popen(
        [sys.executable, "-W", "ignore", "-c", code, str(lp.SWIFT_PROJECT)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        env={**os.environ, "PYTHONPATH": path, "TMPDIR": str(temporary)},
    )  # fmt: skip
    children = []
    for line in parent.stdout:
        if line.startswith("PID"):
            children.append(int(line.split()[1]))
        if len(children) == 2:
            break
    time.sleep(4.0)  # into the compilation
    # the f32 process has less to do and may have ended already
    assert parent.poll() is None and any(map(_alive, children))
    parent.send_signal(number)
    parent.wait(30)
    parent.stdout.close()
    # A child that lost its parent leaves when the compiler next returns to Python.
    assert _wait(lambda: not any(map(_alive, children)), 90)
    if number == signal.SIGTERM:
        assert parent.returncode == 128 + number
        assert list(temporary.glob("nw_law_check_*")) == []


def test_a_failing_second_start_stops_the_first_process(tmp_path, monkeypatch):
    started = []
    real = subprocess.Popen

    def second_fails(*args, **options):
        if started:
            raise OSError("no more processes")
        started.append(real(*args, **options))
        return started[0]

    law = _law(tmp_path / "p")
    monkeypatch.setattr(check.subprocess, "Popen", second_fails)
    with pytest.raises(OSError, match="no more processes"):
        check.device_rows(law)
    assert started[0].poll() is not None


def test_the_time_limit_covers_both_processes_together(tmp_path, monkeypatch):
    law = _law(tmp_path / "p")
    monkeypatch.setattr(check, "TIMEOUT_S", 3)
    began = time.monotonic()
    rows = check.device_rows(law)
    assert time.monotonic() - began < 6.0
    assert [row["ok"] for row in rows] == [False, False]
    assert all("the device checks may take 3 s" in row["detail"] for row in rows)


# Whole runs


@pytest.mark.slow
def test_a_wrong_reference_value_is_found_by_the_device_run_alone(tmp_path):
    spec = importlib.util.spec_from_file_location("fx", lp.FIXTURES / "make_fixtures.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    fixtures.build_broken(tmp_path)
    result = _run([tmp_path / "wrong_reference_value"], cwd=tmp_path)
    assert result.returncode == 1, result.stdout + result.stderr
    failed = [line for line in result.stdout.splitlines() if "FAILED" in line]
    assert "6x6" not in result.stderr and "about a minute" in result.stderr
    assert len(failed) == 1 and "R against the reference file" in failed[0], result.stdout
    assert "cases[0], p[5]" in result.stdout and "0 problem(s)" in result.stdout


@pytest.mark.slow
def test_a_residual_law_passes_every_device_check(tmp_path):
    result = _run([lp.RESIDUAL_PROJECT], cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in (
        "stress against the reference file",
        "state against the reference file",
        "tangent against the reference file",
        "guess strictly inside the bounds",
        "jacobian against differences, at the solution",
        "jacobian against differences, beside the solution",
        "r_eps against differences",
        "s_x against differences",
        "s_eps against differences",
        "tangent against differences of the update",
        "same result with default_fp f32 and f64",
    ):
        assert name in result.stdout, result.stdout


# Broken local_residual/1 packages of make_fixtures.py and the check that must fail.
BROKEN_RESIDUAL = {
    "wrong_jacobian": "jacobian against differences, at the solution",
    "wrong_r_eps": "r_eps against differences",
    "guess_outside_bounds": "guess strictly inside the bounds",
}


@pytest.fixture(scope="module")
def broken_packages(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("fx", lp.FIXTURES / "make_fixtures.py")
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    target = tmp_path_factory.mktemp("broken")
    fixtures.build_broken(target)
    return target


@pytest.mark.slow
@pytest.mark.parametrize("name", BROKEN_RESIDUAL)
def test_a_broken_residual_law_is_refused_by_its_device_run(broken_packages, name):
    result = _run([broken_packages / name], cwd=broken_packages)
    assert result.returncode == 1, result.stdout + result.stderr
    failed = [line for line in result.stdout.splitlines() if "FAILED" in line]
    assert any(BROKEN_RESIDUAL[name] in line for line in failed), result.stdout
    assert "0 problem(s)" in result.stdout


@pytest.mark.slow
def test_a_constant_in_the_default_precision_is_found(tmp_path):
    """The static check refuses the bare constant, so the device part is called directly."""
    body = lp.VOCE["body"].replace("row[2] * p", "row[2] * p * 1.1")
    law = _law(
        tmp_path / "p", body=body,
        R=lambda p, sigma0, Q, b: sigma0 - Q * np.expm1(-1.1 * b * p),
        dR=lambda p, sigma0, Q, b: Q * b * np.exp(-1.1 * b * p),
    )  # fmt: skip
    rows = check.device_rows(law)
    failed = _failed(rows)
    assert "same result with default_fp f32 and f64" in failed
    # dR lacks the factor 1.1 as well, in the code and in the reference file
    assert "dR against differences of R" in failed
    assert "dR against the reference file" not in failed
    assert any(c.startswith("tangent against differences") for c in failed)


def test_a_device_file_that_does_not_compile_fails_with_the_message(tmp_path):
    body = "        return row[0] + undefined_name, row[1]\n"
    rows = check.device_rows(_law(tmp_path / "p", body=body))
    assert not any(row["ok"] for row in rows) and "undefined_name" in rows[0]["detail"]


# The template in examples/constit


def test_the_template_passes_the_static_check_and_matches_its_script(tmp_path, no_device):
    from ticonstit.user_law.target_package import check_package

    project = tmp_path / "copy"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__"))
    assert check_package(project) == []
    before = json.loads((lp.root_of(project) / "reference/double_voce.json").read_text())
    done = subprocess.run([sys.executable, project / "update_package.py"], capture_output=True)
    assert done.returncode == 0, done.stderr
    assert check_package(project) == []
    after = json.loads((lp.root_of(project) / "reference/double_voce.json").read_text())
    for a, b in zip(before["cases"], after["cases"], strict=True):
        assert a["parameters"] == b["parameters"]
        for key in ("p", "R", "dR"):
            np.testing.assert_allclose(a[key], b[key], rtol=1e-14)


def test_the_template_runs_after_the_changes_its_readme_lists(tmp_path):
    """Every name changed as in the table of the README, then installed as a wheel is."""
    project = tmp_path / "copy"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__"))
    root = project / "src" / "law_template"
    for path in list(root.rglob("double_voce.*")):
        path.rename(path.with_name(f"my_radius{path.suffix}"))
    root = root.rename(root.with_name("my_laws"))

    def edit(path, *pairs):
        text = path.read_text("utf-8")
        for old, new in pairs:
            assert old in text, (path, old)
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")

    edit(project / "pyproject.toml", ("law-template", "lab-laws"), ("law_template", "my_laws"),
         ("DoubleVoce = ", "MyLaw = "))  # fmt: skip
    edit(root / "my_radius.py", ("DoubleVoceRadius", "MyRadius"))
    edit(root / "spec/my_radius.yaml", ("DoubleVoce", "MyLaw"))
    edit(root / "nw_target.json", ("double_voce.py:DoubleVoceRadius", "my_radius.py:MyRadius"),
         ('"DoubleVoce"', '"MyLaw"'), ("double_voce", "my_radius"))  # fmt: skip
    done = subprocess.run([sys.executable, project / "update_package.py"], capture_output=True)
    assert done.returncode == 0, done.stderr
    from ticonstit.user_law.target_package import check_package

    assert check_package(project) == []
    lp.install_wheel(tmp_path / "site", project)
    run = _run([], tmp_path / "site", script=project / "run.py", cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "MyLaw 1 from lab-laws 0.1.0" in run.stdout


@pytest.mark.slow
def test_the_template_installs_and_runs_outside_the_repository(tmp_path):
    """A real build and install into a temporary folder, without network."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv, whose bundled uv_build builds the wheel offline")
    project, site = tmp_path / "my_project", tmp_path / "site"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__"))
    command = [uv, "pip", "install", "--offline", "--no-deps", "--python", sys.executable,
               "--target", site, project]  # fmt: skip
    done = subprocess.run(list(map(str, command)), capture_output=True, text=True, cwd=tmp_path)
    if done.returncode and "uv_build" in done.stderr and "offline" in done.stderr.lower():
        pytest.skip("this uv does not match the uv_build range and cannot download it")
    assert done.returncode == 0, done.stderr
    run = _run([], site, script=project / "run.py", cwd=tmp_path)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "DoubleVoce 1 from law-template 0.1.0" in run.stdout
    result = _run(["law-template"], site, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(site) in result.stdout and result.stdout.rstrip().endswith("passed")

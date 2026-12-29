"""``tifem-to-vtu`` argument parsing and input checks; none of these reach taichi."""

import pytest

from tifem.cli.to_vtu import _build_parser, main


def test_spr_fits_are_linear_by_default(tmp_path):
    assert _build_parser().parse_args([str(tmp_path)]).spr_order == "Linear"


def test_help_exits_zero_and_names_the_command(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "tifem-to-vtu" in out
    assert "dump_dir" in out


def test_missing_dump_dir_argument_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2
    assert "dump_dir" in capsys.readouterr().err


def test_unknown_arch_is_rejected(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([str(tmp_path), "--arch", "tpu"])
    assert excinfo.value.code == 2
    assert "--arch" in capsys.readouterr().err


def test_nonexistent_dump_dir_returns_error(tmp_path, capsys):
    assert main([str(tmp_path / "absent")]) == 1
    assert "dump directory not found" in capsys.readouterr().err


def test_dump_dir_without_manifest_returns_error(tmp_path, capsys):
    assert main([str(tmp_path)]) == 1
    assert "manifest.json" in capsys.readouterr().err

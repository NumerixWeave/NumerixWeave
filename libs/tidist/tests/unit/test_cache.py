"""Rank-suffixed Taichi offline-cache directory of ``tidist.cache``."""

from __future__ import annotations

import os
import sys

import pytest

from tidist.cache import (
    CACHE_PATH_VARIABLE,
    default_cache_path,
    rank_cache_path,
    set_rank_cache_path,
)


def test_suffix_extends_the_job_kit_slot(tmp_path):
    base = str(tmp_path / "ticache" / "mgpu_probe" / "cuda")
    env = {CACHE_PATH_VARIABLE: base, "SLURM_LOCALID": "2"}
    path = set_rank_cache_path(environ=env)
    assert path == os.path.join(base, "rank2")
    assert env[CACHE_PATH_VARIABLE] == path


def test_suffix_is_applied_once():
    env = {CACHE_PATH_VARIABLE: "/cache/slot/cuda", "LOCAL_RANK": "1"}
    first = set_rank_cache_path(environ=env)
    second = set_rank_cache_path(environ=env)
    assert first == second == os.path.join("/cache/slot/cuda", "rank1")


def test_explicit_local_rank_overrides_the_environment():
    env = {CACHE_PATH_VARIABLE: "/cache/slot/x64", "SLURM_LOCALID": "0"}
    assert set_rank_cache_path(3, env) == os.path.join("/cache/slot/x64", "rank3")


def test_missing_local_rank_leaves_the_environment_unchanged():
    env = {CACHE_PATH_VARIABLE: "/cache/slot/cuda"}
    assert set_rank_cache_path(environ=env) is None
    assert env == {CACHE_PATH_VARIABLE: "/cache/slot/cuda"}


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX cache location")
def test_unset_path_falls_back_to_taichis_default():
    env = {"HOME": "/srv/runner", "OMPI_COMM_WORLD_LOCAL_RANK": "1"}
    assert default_cache_path(env) == "/srv/runner/.cache/taichi/ticache"
    assert set_rank_cache_path(environ=env) == "/srv/runner/.cache/taichi/ticache/rank1"
    env = {"XDG_CACHE_HOME": "/scratch/xdg", CACHE_PATH_VARIABLE: ""}
    assert rank_cache_path(0, env) == "/scratch/xdg/taichi/ticache/rank0"


def test_default_path_matches_taichi():
    pytest.importorskip("taichi")
    from taichi.lang import impl

    assert os.path.normpath(default_cache_path()) == os.path.normpath(
        impl.default_cfg().offline_cache_file_path
    )


def test_negative_local_rank_is_refused():
    with pytest.raises(ValueError):
        rank_cache_path(-1, {})

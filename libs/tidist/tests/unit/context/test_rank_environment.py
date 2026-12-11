"""Rank discovery from torch-style, Open MPI and Slurm launcher variables."""

from __future__ import annotations

import pytest

from tidist import RankEnvironment, rank_from_environment
from tidist.cache import rank_cache_path, set_rank_cache_path
from tidist.device import bind_from_environment, local_rank_from_environment


def test_no_launcher_is_rank_zero_of_one():
    assert rank_from_environment({}) == RankEnvironment(0, 1, 0, "default")


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"RANK": "3", "WORLD_SIZE": "4", "LOCAL_RANK": "1"}, (3, 4, 1, "torch")),
        (
            {
                "OMPI_COMM_WORLD_RANK": "2",
                "OMPI_COMM_WORLD_SIZE": "3",
                "OMPI_COMM_WORLD_LOCAL_RANK": "0",
            },
            (2, 3, 0, "openmpi"),
        ),
        ({"SLURM_PROCID": "5", "SLURM_NTASKS": "8", "SLURM_LOCALID": "1"}, (5, 8, 1, "slurm")),
        ({"SLURM_PROCID": "1", "SLURM_NPROCS": "2"}, (1, 2, 0, "slurm")),
        ({"SLURM_PROCID": "0"}, (0, 1, 0, "slurm")),  # batch script outside a step
        ({"RANK": "1", "WORLD_SIZE": "2"}, (1, 2, 0, "torch")),  # local rank defaults to 0
    ],
)
def test_each_launcher_is_read(env, expected):
    found = rank_from_environment(env)
    assert (found.rank, found.size, found.local_rank, found.source) == expected


def test_the_launcher_nearest_the_process_wins():
    env = {
        "SLURM_PROCID": "0",
        "SLURM_NTASKS": "1",
        "SLURM_LOCALID": "0",
        "OMPI_COMM_WORLD_RANK": "1",
        "OMPI_COMM_WORLD_SIZE": "2",
        "RANK": "3",
        "WORLD_SIZE": "4",
        "LOCAL_RANK": "3",
    }
    assert rank_from_environment(env).source == "torch"
    del env["RANK"]
    assert rank_from_environment(env).source == "openmpi"
    del env["OMPI_COMM_WORLD_RANK"]
    assert rank_from_environment(env).source == "slurm"


def test_nw_local_rank_overrides_the_local_rank():
    env = {"SLURM_PROCID": "1", "SLURM_NTASKS": "2", "SLURM_LOCALID": "1", "NW_LOCAL_RANK": "0"}
    assert rank_from_environment(env).local_rank == 0


@pytest.mark.parametrize(
    "env",
    [
        {"RANK": "0"},  # size missing
        {"OMPI_COMM_WORLD_RANK": "0"},
        {"RANK": "2", "WORLD_SIZE": "2"},  # rank out of range
        {"RANK": "x", "WORLD_SIZE": "2"},
        {"RANK": "-1", "WORLD_SIZE": "2"},
        {"RANK": "0", "WORLD_SIZE": "0"},
    ],
)
def test_malformed_launcher_variables_are_rejected(env):
    with pytest.raises(ValueError):
        rank_from_environment(env)


@pytest.mark.parametrize(
    ("env", "local"),
    [
        # torch rank with only Open MPI's local rank set: the local rank still comes through.
        ({"RANK": "1", "WORLD_SIZE": "2", "OMPI_COMM_WORLD_LOCAL_RANK": "1"}, 1),
        # Open MPI rank under a stray LOCAL_RANK from an inner launcher.
        (
            {
                "OMPI_COMM_WORLD_RANK": "1",
                "OMPI_COMM_WORLD_SIZE": "2",
                "OMPI_COMM_WORLD_LOCAL_RANK": "1",
                "LOCAL_RANK": "0",
            },
            0,
        ),
        ({"SLURM_PROCID": "1", "SLURM_NTASKS": "2", "SLURM_LOCALID": "1"}, 1),
    ],
)
def test_context_device_and_cache_resolve_the_same_local_rank(env, local):
    assert rank_from_environment(env).local_rank == local
    assert local_rank_from_environment(env)[0] == local
    cache_env = dict(env)
    assert set_rank_cache_path(environ=cache_env) == rank_cache_path(local, env)
    bound = dict(env, CUDA_VISIBLE_DEVICES="0,1")
    assert bind_from_environment(bound).local_rank == local


def test_a_malformed_local_rank_is_a_value_error():
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        rank_from_environment({"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "x"})

"""Transport construction checks; host backend and device fence choice from the environment."""

from __future__ import annotations

import pytest

from tidist.transport import (
    FENCES,
    CudaMpiTransport,
    NcclTransport,
    TorchTensorTransport,
    TransportUnavailable,
    create_host_transport,
    fence_from_environment,
    launched_under_mpi,
)


def test_cuda_mpi_slot_refuses_construction():
    with pytest.raises(TransportUnavailable, match=r"'cuda_mpi' transport .* not implemented"):
        CudaMpiTransport(rank=0, size=2)


def test_nccl_without_a_rendezvous_is_unavailable():
    # Without torch the transport names the extra; with it, the missing rendezvous.
    with pytest.raises(TransportUnavailable, match=r"nw-tidist\[torch\]|MASTER_ADDR"):
        NcclTransport(rank=0, size=2, environ={})


def test_fence_defaults_to_stream_and_reads_the_environment():
    assert FENCES == ("stream", "sync")
    assert fence_from_environment({}) == "stream"
    assert fence_from_environment({"NW_TIDIST_NCCL_FENCE": " SYNC "}) == "sync"
    with pytest.raises(ValueError, match="NW_TIDIST_NCCL_FENCE"):
        fence_from_environment({"NW_TIDIST_NCCL_FENCE": "event"})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"fence": "event"}, "fence"),
        ({"device": "cuda:1"}, "ordinal 0"),
        ({"device": "mps"}, "device must be"),
        ({"device": "cpu:0"}, "device must be"),
    ],
)
def test_device_transport_arguments_are_checked_before_any_rendezvous(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TorchTensorTransport(rank=0, size=2, environ={}, **kwargs)


def test_mpi_launch_is_recognised_from_launcher_variables():
    assert not launched_under_mpi({})
    assert not launched_under_mpi({"SLURM_PROCID": "0", "RANK": "0"})
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"):
        assert launched_under_mpi({name: "2"})
        # torchrun under srun: the ranks inherit the variables, but MPI did not start them.
        assert not launched_under_mpi({name: "2", "TORCHELASTIC_RUN_ID": "none"})


def test_unknown_host_backend_is_rejected():
    with pytest.raises(ValueError, match="host backend"):
        create_host_transport(rank=0, size=1, backend="ucx", environ={})


def test_gloo_without_rendezvous_variables_names_the_fix(monkeypatch):
    pytest.importorskip("torch.distributed")
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a default process group already exists in this process")
    for name in ("MASTER_ADDR", "MASTER_PORT", "NW_TIDIST_INIT_METHOD"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(TransportUnavailable, match="MASTER_ADDR and MASTER_PORT"):
        create_host_transport(rank=0, size=2, backend="gloo", environ={})


def test_gloo_rendezvous_reads_the_passed_environment_not_os_environ(monkeypatch):
    pytest.importorskip("torch.distributed")
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a default process group already exists in this process")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    monkeypatch.setenv("NW_TIDIST_INIT_METHOD", "file:///nonexistent/store")
    with pytest.raises(TransportUnavailable, match="MASTER_ADDR and MASTER_PORT"):
        create_host_transport(rank=0, size=2, backend="gloo", environ={})


def test_env_rendezvous_keeps_env_url_only_when_os_environ_agrees(monkeypatch):
    from tidist.transport.torchdist import _env_rendezvous

    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")
    same = {"MASTER_ADDR": "10.0.0.1", "MASTER_PORT": "29500"}
    assert _env_rendezvous(same) == "env://"
    other = {"MASTER_ADDR": "10.0.0.2", "MASTER_PORT": "29501"}
    assert _env_rendezvous(other) == "tcp://10.0.0.2:29501"
    assert _env_rendezvous({"MASTER_ADDR": "fe80::1", "MASTER_PORT": "1"}) == "tcp://[fe80::1]:1"

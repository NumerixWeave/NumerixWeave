"""Replicated explicit dynamics against the serial model on the same mesh."""

import json

import numpy as np
import pytest
import taichi as ti
from _helpers.ghost_copies import assert_copies_agree
from _helpers.parallel_explicit import LOAD, LOADED_NODE, RHO, STEPS, config, mesh, rank_program

from tidist.testing import RankFailure, RankTimeout, run_ranks


def ranks(count, directory, size, damage, fault=None, debug=False, transport_timeout=None):
    return run_ranks(
        count,
        rank_program,
        directory,
        size,
        damage,
        fault,
        debug,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=600,
        transport_timeout=transport_timeout,
    )


@pytest.mark.parametrize(
    ("size", "damage", "debug"),
    [(2, False, False), (2, True, False), (3, False, True), (3, False, False)],
)
def test_explicit_cut_matches_serial(tmp_path, size, damage, debug):
    ((reference, serial_controls),) = ranks(1, tmp_path, size, damage)
    pieces = ranks(size, tmp_path, size, damage, debug=debug)
    shared = set.intersection(*(set(nodes) for nodes, _, _, _, _ in pieces))
    assert shared
    assert_copies_agree(reference, pieces)
    maxima = dict.fromkeys(reference, 0.0)
    for i, (nodes, elements, fields, max_ulp, controls) in enumerate(pieces):
        assert controls == serial_controls
        assert len(elements) == 1 and len(nodes) == 8
        assert fields.keys() == reference.keys()
        if size == 2:
            np.testing.assert_allclose(
                fields["mass"][np.isin(nodes, list(shared))], 3 * RHO / 8, rtol=1e-12
            )
        for name, value in fields.items():
            ids = elements if name.endswith(("/Stress", "/Strain")) else nodes
            serial = reference[name][ids]
            maxima[name] = max(maxima[name], float(np.max(np.abs(value - serial))))
            if size == 2:
                atol = 1e-10
                if name.endswith(("/Displacement", "/Velocity")):
                    step, field = name.split("/")
                    scale = reference[name]
                    if int(step):
                        previous = f"{int(step) - 1}/{field}"
                        value = value - fields[previous]
                        scale = scale - reference[previous]
                        serial = scale[ids]
                    atol *= np.max(np.abs(scale))
                np.testing.assert_allclose(value, serial, rtol=1e-11, atol=atol, err_msg=name)
            else:
                np.testing.assert_allclose(
                    value,
                    serial,
                    rtol=1e-10,
                    atol=1e-10 * np.max(np.abs(reference[name])),
                    err_msg=name,
                )
        record = json.loads((tmp_path / "out" / f"parallel_rank{i:04d}.json").read_text())
        assert record["start_guard"]["fields"] > 0 and record["max_ghost_ulp"] == max_ulp
    print("maximum absolute differences", maxima)
    np.testing.assert_allclose(reference["start residual"].sum(axis=0), -LOAD, atol=1e-10)
    assert np.linalg.norm(reference["1/Acceleration"][LOADED_NODE]) > 0
    if damage:
        phase = reference[f"{STEPS}/Phi"]
        assert 0 < phase[LOADED_NODE] < 1 and phase.max() > 0.01


@pytest.mark.parametrize(
    ("fault", "damage", "message"),
    [
        ("output", False, "local output failure"),
        ("abort", False, "local force failure"),
        ("abort", True, "local force failure"),
        ("skipped_damage", True, "failure after skipped damage sweep"),
        ("damage_abort", True, "local damage residual failure"),
        ("config", False, "missing.yaml"),
        ("inversion", True, "Gauss"),
        ("step_inversion", True, "Gauss"),
    ],
)
def test_rank_local_failure_reaches_both_ranks(tmp_path, fault, damage, message):
    config(tmp_path, *mesh(2), damage, False)
    if fault == "config":
        cfg = config(tmp_path, *mesh(2), damage, True)
        (tmp_path / "config.yaml").write_text(cfg.model_dump_json(exclude_unset=True))
    errors = ranks(2, tmp_path, 2, damage, fault)
    assert errors[0] == errors[1]
    assert "rank 1" in errors[0] and message.lower() in errors[0].lower()


def test_an_unknown_region_is_refused_on_every_rank(tmp_path):
    config(tmp_path, *mesh(2), False, False)
    for error in ranks(2, tmp_path, 2, False, "regions"):
        assert "the mesh has no region 7; the closest is 0" in error


@pytest.mark.parametrize(
    "fault",
    [
        "pack_abort",
        "refresh_abort",
        "debug_refresh_abort",
        "host_assembly_abort",
        "ghost_check_abort",
    ],
)
def test_failure_inside_an_exchange_aborts_every_rank(tmp_path, fault):
    # Rank 0 may then be waiting for rank 1's messages, where no status check can reach it,
    # so rank 1 must end the job without reporting a result. Rank 0 sees the connection
    # close: it aborts too if it was inside an exchange, or fails its next collective.
    # Neither rank waits out the transport timeout.
    config(tmp_path, *mesh(2), False, False)
    debug = fault == "debug_refresh_abort"  # parallel.refresh_every is set only in debug
    with pytest.raises(RankFailure) as caught:
        ranks(2, tmp_path, 2, False, fault, debug=debug, transport_timeout=120)
    failure = caught.value
    assert not isinstance(failure, RankTimeout), str(failure)
    assert "before reporting a result" in failure.tracebacks.get(1, ""), str(failure)
    assert failure.exitcodes[1] == 1, str(failure)
    # On a busy machine rank 0 may still compile when rank 1 ends; the launcher then stops it.
    if "stopped rank 0" not in str(failure):
        peer = failure.tracebacks.get(0, "")
        assert "before reporting a result" in peer or "closed its connection" in peer, str(failure)
        assert failure.exitcodes[0] == 1, str(failure)
    assert "timed out" not in str(failure)

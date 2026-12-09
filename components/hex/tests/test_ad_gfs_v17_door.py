# SPDX-License-Identifier: Apache-2.0
"""CPU pieces of the gfs_v17 window door (woof.hex.ad.gfs_v17_door, woof.hex.ad.gfs_v17_window): the metric's seed is
its exact derivative, the column chunks cover every column once, and the card price picks a chunk that fits.

THE BREAKAGE THIS PREVENTS: a seed that is not dJ/dx makes a self-consistent gradient of the wrong measure (the dot
test passes, the answer is wrong); a chunking that skips or repeats a column gives a physics tendency for some other
mesh; a chunk priced above the card stops the window at its first step instead of before it starts.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex.ad import gfs_v17_door as g
from woof.hex.ad import gfs_v17_window as w


def _state(rng, nz=5, nc=7, ne=11):
    rho = 0.5 + rng.random((nz, nc))
    return {"rho": rho, "rho_theta": rho * (280.0 + 20.0 * rng.random((nz, nc))),
            "rho_u": rng.standard_normal((nz, ne)), "rho_w": rng.standard_normal((nz + 1, nc)),
            "scalars": np.stack([1e-3 + 1e-2 * rng.random((nz, nc)), 1e-4 * rng.random((nz, nc)),
                                 1e5 * rng.random((nz, nc))])}


#: qv, qc and a number concentration (not water mass); layer thicknesses of the height coordinate
_COLUMN = g.column_of([30.0, 60.0, 120.0, 400.0, 900.0], ["qv", "qc", "ni"])


@pytest.mark.parametrize("name", sorted(g.METRICS))
def test_metric_seed_is_the_metric_derivative(name):
    rng = np.random.default_rng(3)
    x = _state(rng)
    wts = np.where(rng.random(7) > 0.4, 1.0 + rng.random(7), 0.0)
    levels = [1, 2, 4]
    seed = g.metric_seed(x, name, wts, levels, _COLUMN)
    d = {k: rng.standard_normal(np.shape(v)) * (1e-3 * np.abs(v) + 1e-9) for k, v in x.items()}
    h = 1e-2   # d is 1e-3 of each value: h 1e-2 keeps the central difference above binary64 rounding of J
    fd = (g.metric_value(g.axpy(x, h, d), name, wts, levels, _COLUMN)
          - g.metric_value(g.axpy(x, -h, d), name, wts, levels, _COLUMN)) / (2 * h)
    assert g.vdot(seed, d) == pytest.approx(fd, rel=1e-7)


def test_ps_is_the_weight_of_the_column_and_its_water():
    """ps = g sum_k dzeta_k rho_k (1 + water mass mixing ratios), area weighted; a number concentration adds no
    weight. THE BREAKAGE THIS PREVENTS: the gfs_v17 window offered no surface-pressure measure, so the gradient of a
    pressure forecast could not be asked for from a door."""
    nz, nc = 5, 3
    x = {"rho": np.full((nz, nc), 2.0), "rho_theta": np.full((nz, nc), 600.0), "rho_u": np.zeros((nz, 4)),
         "rho_w": np.zeros((nz + 1, nc)),
         "scalars": np.stack([np.full((nz, nc), 0.01), np.full((nz, nc), 0.002), np.full((nz, nc), 7e4)])}
    wts = np.array([1.0, 3.0, 0.0])
    want = g.GRAVITY * sum([30.0, 60.0, 120.0, 400.0, 900.0]) * 2.0 * 1.012
    assert g.metric_value(x, "ps", wts, list(range(nz)), _COLUMN) == pytest.approx(want, rel=1e-13)
    seed = g.metric_seed(x, "ps", wts, list(range(nz)), _COLUMN)
    assert not np.any(seed["scalars"][2]) and not np.any(seed["rho_theta"])


def test_ps_refuses_levels_by_name():
    import argparse
    args = argparse.Namespace(metric="ps", levels="1-5")
    with pytest.raises(g.GfsV17DoorError, match="--levels with --metric ps"):
        g.refuse_words(args, "sensitivity")
    g.refuse_words(argparse.Namespace(metric="ps", levels=None), "sensitivity")


@pytest.mark.parametrize("ncol,chunk", [(40962, 0), (40962, 8192), (163842, 8192), (10, 3), (5, 5), (5, 9)])
def test_column_chunks_cover_every_column_once(ncol, chunk):
    seen = np.zeros(ncol, int)
    for sl in w.column_chunks(ncol, chunk):
        seen[sl] += 1
    assert (seen == 1).all()


def test_the_chunk_is_the_measured_size_and_never_the_whole_mesh_by_default():
    """THE BREAKAGE THIS PREVENTS: on a large card the whole mesh became one physics chunk, whose twins' tapes fit
    no card."""
    cells, edges, levels = 163842, 491520, 55
    assert g.choose_chunk(cells, edges, levels, 10**7, None) == g.DEFAULT_CHUNK
    assert g.choose_chunk(cells, edges, levels, None, None) == g.DEFAULT_CHUNK
    assert g.choose_chunk(cells, edges, levels, 30_000, 4096) == 4096          # --chunk-cols is taken as given
    assert g.choose_chunk(1000, 3000, levels, 30_000, None) == 1000            # a mesh smaller than a chunk
    km120 = (40962, 122880, 55)                                                # the physics chunk is the larger term
    small = g.choose_chunk(*km120, g.need_card_mib(*km120, 1024, True), None)
    assert small == 1024                                                       # halved until host offload fits
    assert g.choose_chunk(cells, edges, levels, 31_500, None) == g.DEFAULT_CHUNK   # 60 km: a smaller chunk buys nothing


def test_the_door_prices_the_measured_windows_and_moves_the_reverse_to_the_host_on_a_small_card():
    """The price against the door's own runs (MEASURED_FROM), and the choice it makes from it.
    THE BREAKAGE THIS PREVENTS: the door priced a 60 km window at 12,677 MiB, admitted it on a 32 GB card and ran
    out of the card in the dynamics' reverse nine minutes later."""
    km120 = (40962, 122880, 55)
    km60 = (163842, 491520, 55)
    # 120 km with the step's tape on the card: the run held 31,078 MiB of a 32 GB card
    assert 28_000 <= g.need_card_mib(*km120, 2048, False) <= 32_149
    # 60 km with the tape on the card is a large card's window (76,418 MiB measured on a 96 GB card)
    assert 76_418 <= g.need_card_mib(*km60, 2048, False) <= 97_000
    plan = g.plan_card(*km60, 97_000, None)
    assert not plan["offload"] and plan["need_mib"] <= 97_000
    # 60 km on a 32 GB card: the reverse kept on the host still needs 33.2 GB on the card (the run stopped there),
    # so the price is over the card and the door refuses it before anything runs; a 48 GB card is priced to hold it
    plan = g.plan_card(*km60, 32_149, None)
    assert plan["offload"] and 32_607 < plan["need_mib"] <= 46_000
    assert not g.plan_card(*km120, 32_149, None)["offload"]
    assert g.plan_card(*km120, 97_000, None, "1")["offload"] and not g.plan_card(*km60, 32_149, None, "0")["offload"]
    assert g.plan_card(*km120, 32_149, None, "1")["need_mib"] <= 32_149       # 120 km fits a 32 GB card either way
    # the host: 22.4 GB at 120 km and 42.8 GB at 60 km for two steps, and a long window asks for a large host
    assert 20_000 <= g.host_need_mib(*km120, 2) <= 26_000
    assert 38_000 <= g.host_need_mib(*km60, 2) <= 47_000
    assert g.host_need_mib(*km60, 60) > 400_000
    assert g.spill_need_mib(*km60) > g.spill_need_mib(*km120) > 0


def test_bump_peaks_at_its_centre_and_level():
    geo = {"latCell": np.array([20.4, 30.0, -10.0]), "lonCell": np.array([-26.2, -26.2, 100.0])}
    b = g.bump(geo, 40, "20.4,-26.2", 32, 1.0, 1200.0, 4.0)
    assert b.shape == (40, 3) and b[31, 0] == pytest.approx(1.0) and b.argmax() == 31 * 3
    assert b[31, 2] < 1e-6


def test_a_step_with_a_missing_or_stale_twin_is_refused_by_name_before_the_card(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the window ran a step with a piece missing from its derivative (or a twin of a
    forward that has since changed) and printed a gradient of another model."""
    from woof.hex.ad import rows
    monkeypatch.setattr(rows, "no_derivative_reason",
                        lambda suite: "GFS v17 physics has no whole-step tangent-linear or adjoint yet: ... no "
                                      "derivative yet for: mp_tempo (forward pin stale)")
    with pytest.raises(g.GfsV17DoorError, match=r"sensitivity --suite gfs_v17: no derivative: .*mp_tempo \(forward "
                                                r"pin stale\)\. Nothing ran on a card"):
        g.refuse_uncovered("sensitivity")
    monkeypatch.setattr(rows, "no_derivative_reason", lambda suite: None)
    g.refuse_uncovered("sensitivity")   # every piece covered: the door goes on


def test_the_door_restarts_once_in_strict_numerics_and_never_loops(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: hex's command line sets the engine's numerics from its own word after a restart,
    so a restart that set only the engine's restarted again for ever (1 Dec, 186 restarts in a card lease)."""
    import os
    calls = []
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: calls.append(env))
    for name in (g.STRICT_ENV, g.HEX_STRICT_ENV, g.REEXEC_ENV):
        monkeypatch.delenv(name, raising=False)
    g.strict_process("adjoint-test")
    assert calls and calls[0][g.STRICT_ENV] == "strict" and calls[0][g.HEX_STRICT_ENV] == "strict"
    monkeypatch.setenv(g.REEXEC_ENV, "1")
    monkeypatch.setenv(g.STRICT_ENV, "fast")
    with pytest.raises(g.GfsV17DoorError, match="needs strict numerics"):
        g.strict_process("adjoint-test")
    monkeypatch.setenv(g.STRICT_ENV, "strict")
    monkeypatch.setenv(g.HEX_STRICT_ENV, "strict")
    g.strict_process("adjoint-test")   # already strict: returns, no restart
    assert len(calls) == 1


def test_a_mesh_with_no_grid_file_is_a_one_line_refusal(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a mesh name the machine has no grid for ended in a traceback of the row helper's
    error instead of the door's refusal naming where the grid goes."""
    import argparse
    from woof.hex.ad import rows
    monkeypatch.setenv(rows.MESH_PATH_ENV, str(tmp_path))
    monkeypatch.setattr(rows, "mesh_search_dirs", lambda: [tmp_path])
    args = argparse.Namespace(suite="gfs_v17", mesh="x1.nomesh", init=str(tmp_path), out=str(tmp_path / "out"))
    with pytest.raises(g.GfsV17DoorError, match=r"adjoint-test --suite gfs_v17: --mesh x1\.nomesh: no grid file "
                                                r"found .*Nothing ran"):
        g.Run(args, "adjoint-test")


def test_every_chunk_takes_the_whole_mesh_resolution_row_of_the_drag():
    """THE BREAKAGE THIS PREVENTS: the window's drag, built per column chunk, chose its GFS resolution row from the
    chunk's own cells; on a mesh of varying cell size a fine chunk took another row than the forecast."""
    whole = pytest.importorskip("woof.core.gfs_v17_whole_mesh")
    area = np.concatenate([np.full(900, 60_000.0**2), np.full(100, 3_000.0**2)])   # a refined patch of 3 km cells
    chunk = area[900:]
    try:
        whole.clear()
        assert np.sqrt(whole.cell_area(chunk).mean()) == pytest.approx(3_000.0)     # as the engine reads it unhelped
        assert g.whole_mesh_cell_area(area) is True
        got = whole.cell_area(chunk)
        assert got.shape == area.shape and np.array_equal(got, area)
        assert np.sqrt(got.mean()) == pytest.approx(np.sqrt(area.mean()))
    finally:
        whole.clear()


def test_the_parameter_gradient_takes_its_arrays_from_the_host_or_the_card():
    """THE BREAKAGE THIS PREVENTS: param-grad stopped after its first dynamics reverse, multiplying a host array
    by a card array."""
    class OnCard:   # stands in for a card array: its words come back with get()
        def __init__(self, a):
            self._a = np.asarray(a)

        def get(self):
            return self._a
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((3, 4)).astype(np.float32)
    want = float(np.sum(a * b.astype(np.float64)))
    assert g.tendency_dot(a, b) == want
    assert g.tendency_dot(OnCard(a), b) == want
    assert g.tendency_dot(a, OnCard(b)) == want


def test_what_the_derivative_did_not_carry_is_named():
    """THE BREAKAGE THIS PREVENTS: a kernel with no derivative rule, or a pointer table the engine did not follow,
    dropped its part from the tangent and the adjoint alike and the door printed nothing."""
    class Window:
        unruled_kernels = {"validate_prep_v841_f32", "some_kernel_f32"}
        unfollowed_tables = {("other_kernel_f32", 4)}
    found = g.not_carried(Window())
    assert found == {"kernels_without_a_rule": ["some_kernel_f32"],
                     "pointer_tables_not_followed": ["other_kernel_f32 argument 4"]}
    lines = g.not_carried_lines("sensitivity", found)
    assert len(lines) == 2 and "some_kernel_f32" in lines[0] and "other_kernel_f32 argument 4" in lines[1]
    assert g.not_carried_lines("sensitivity", g.not_carried(object())) == []


def test_param_grad_checks_its_largest_multipliers_one_at_a_time():
    """THE BREAKAGE THIS PREVENTS: param-grad's check moved every multiplier together and a failure named none."""
    grads = {"theta": -4.2e-2, "qv": 2.3e-2, "qc": -2.0e-3, "u": -1.1e-3, "v": -6.3e-4, "qi": -4.8e-5, "qg": 0.0}
    assert g.parameters_to_check_alone(grads) == ["theta", "qv", "qc", "u"]
    assert g.parameters_to_check_alone(grads, most=2) == ["theta", "qv"]
    assert g.parameters_to_check_alone({"theta": 0.0, "qv": 0.0}) == []
    tend = {"dtheta": np.ones(3), "dqv": np.full(3, 2.0), "du": np.full(3, 3.0)}
    alone = g.scale_tendencies(tend, 1.5, only="qv")
    assert alone["dqv"].tolist() == [3.0] * 3 and alone["dtheta"] is tend["dtheta"] and alone["du"] is tend["du"]
    every = g.scale_tendencies(tend, 2.0)
    assert [every[k].tolist()[0] for k in ("dtheta", "dqv", "du")] == [2.0, 4.0, 6.0]


def test_the_doors_that_run_a_tangent_pay_for_it_at_60_km():
    """The tangent-linear run of the dynamics has no host offload: 32,610 MiB at 60 km on a 96 GB card.
    THE BREAKAGE THIS PREVENTS: adjoint-test priced like sensitivity would be admitted on a 32 GB card at 60 km and
    run out of it in its tangent."""
    km120, km60 = (40962, 122880, 55), (163842, 491520, 55)
    assert g.need_card_mib(*km60, 2048, True, tangent=True) > 32_607
    assert g.need_card_mib(*km120, 2048, False, tangent=True) == g.need_card_mib(*km120, 2048, False)
    assert g.need_card_mib(*km60, 2048, False, tangent=True) == g.need_card_mib(*km60, 2048, False) <= 97_000
    assert g.plan_card(*km60, 32_149, None, tangent=True)["need_mib"] > 32_607   # refused by the door on a 32 GB card


def test_a_derivative_that_failed_its_check_does_not_keep_a_passing_name(tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS: a failed sensitivity left sensitivity.nc and its map where a script that never
    read the exit code would take them for a checked gradient."""
    nc, png = tmp_path / "sensitivity.nc", tmp_path / "map.png"
    nc.write_bytes(b"x")
    png.write_bytes(b"y")
    assert g.withhold("sensitivity", True, [nc, png]) == [str(nc), str(png)] and nc.is_file()
    kept = g.withhold("sensitivity", False, [nc, png, tmp_path / "absent.nc"])
    assert kept[0].endswith("sensitivity.FAILED-CHECK.nc") and kept[1].endswith("map.FAILED-CHECK.png")
    assert not nc.exists() and not png.exists() and (tmp_path / "sensitivity.FAILED-CHECK.nc").read_bytes() == b"x"
    assert "the check FAILED" in capsys.readouterr().out


def test_the_random_pair_reaches_every_field_of_the_window_state():
    """THE BREAKAGE THIS PREVENTS: the transpose was checked on one theta bump against one box mean."""
    rng = np.random.default_rng(8)
    x0, xN = _state(rng), _state(rng)
    x0["scalars"][1] = 0.0                       # a species that is nowhere at the start takes no direction
    d, wts = g.random_pair(x0, xN, 3)
    assert set(d) == set(wts) == set(x0)
    for key in x0:
        assert d[key].shape == np.shape(x0[key]) and wts[key].shape == np.shape(xN[key])
    assert np.all(d["scalars"][1] == 0.0) and np.all(d["scalars"][0] != 0.0)
    for key in ("rho", "rho_theta", "rho_u", "rho_w"):
        assert np.count_nonzero(d[key]) == d[key].size and np.count_nonzero(wts[key]) == wts[key].size
        rel = np.sqrt(np.mean(d[key] ** 2)) / np.sqrt(np.mean(np.asarray(x0[key]) ** 2))
        assert 5e-4 < rel < 2e-3                 # 1e-3 of the field's own size
    again, _ = g.random_pair(x0, xN, 3)
    other, _ = g.random_pair(x0, xN, 4)
    assert np.array_equal(again["rho"], d["rho"]) and not np.array_equal(other["rho"], d["rho"])


def test_adjoint_batch_fits_both_card_and_host_budgets():
    mesh = (10242, 30720, 55)
    base = g.need_card_mib(*mesh, 512, tangent=True)
    host = g.host_need_mib(*mesh, 1, batch_lanes=15)
    two = g.batch_card_extra_mib(*mesh, 2)
    assert g.batch_card_extra_mib(*mesh, 15) == g.batch_card_extra_mib(*mesh, w.AD_TAPE_BATCH)
    assert g.choose_ad_batch_lanes(*mesh, 1, host, card_headroom_mib=two) == 2
    assert g.choose_ad_batch_lanes(*mesh, 1, host, card_headroom_mib=two - 1) == 1
    assert g.choose_ad_batch_lanes(*mesh, 1, None, card_headroom_mib=two - 1) == 1
    host_two = g.host_need_mib(*mesh, 1, batch_lanes=2)
    assert g.choose_ad_batch_lanes(*mesh, 1, host_two, card_headroom_mib=30_000 - base) == 2
    assert g.choose_ad_batch_lanes(*mesh, 1, host, card_headroom_mib=30_000 - base) == 15


def test_adjoint_test_prints_and_admits_its_selected_batch(monkeypatch, tmp_path, capsys):
    import argparse
    from datetime import datetime
    from woof.hex import ad_doors
    from woof.hex.ad import rows

    mesh = (10242, 30720, 55)
    args = argparse.Namespace(mesh="x1.10242", out=tmp_path, steps=1, dt=1200, chunk_cols=512, card="0")
    monkeypatch.setattr(rows, "find_mesh", lambda *a: {"mesh": args.mesh, "grid": tmp_path})
    monkeypatch.setattr(rows, "mesh_facts", lambda *a: dict(zip(("cells", "edges", "levels"), mesh)))
    monkeypatch.setattr(g, "resolve_case", lambda *a: {"init": tmp_path, "start_time": datetime(2024, 5, 21)})
    monkeypatch.setattr(ad_doors, "refuse_no_local_gpu", lambda: None)
    monkeypatch.setattr(ad_doors, "card_of", lambda a: "0")
    monkeypatch.setattr(ad_doors, "total_mib", lambda card: 32149)
    monkeypatch.setattr(g, "card_free_mib", lambda card: 30000)
    monkeypatch.setattr(ad_doors, "host_available_mib", lambda: 100000)
    monkeypatch.setenv(g.OFFLOAD_ENV, "0")
    monkeypatch.delenv(g.FAST_AD_ENV, raising=False)
    monkeypatch.setenv("WOOF_HEX_CARD_SHARE_MIB", "15300")
    small = g.Run(args, "adjoint-test")
    assert 1 <= small.ad_batch_lanes < 15 and small.need_mib <= 15300
    assert small.price["card_free_mib"] == 15300
    assert f"needs about {small.need_mib:,} MiB" in capsys.readouterr().out

    monkeypatch.delenv("WOOF_HEX_CARD_SHARE_MIB")
    large = g.Run(args, "adjoint-test")
    assert large.ad_batch_lanes == 15 and small.need_mib < large.need_mib <= 30000
    assert large.price["card_need_mib"] == large.need_mib
    assert large.need_mib == large.price["need_tape_on_card_mib"] + large.price["ad_batch_card_extra_mib"]
    assert f"needs about {large.need_mib:,} MiB" in capsys.readouterr().out

    monkeypatch.setattr(g, "card_free_mib", lambda card: 10000)
    admitted = []
    monkeypatch.setattr(ad_doors, "admit_card", lambda card, need, wait: admitted.append(need))
    waiting = g.Run(args, "adjoint-test")
    assert waiting.ad_batch_lanes == 1 and admitted == [waiting.price["card_need_mib"]]

    monkeypatch.setenv("WOOF_HEX_CARD_SHARE_MIB", "10000")
    with pytest.raises(ad_doors.CardMemoryError, match="WOOF_HEX_CARD_SHARE_MIB"):
        g.Run(args, "adjoint-test")


def test_window_retries_only_unfinished_seeds_and_releases_failed_batches(monkeypatch, capsys):
    import gc
    from types import SimpleNamespace
    import weakref

    class OutOfMemoryError(MemoryError):
        pass

    cp = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemoryError)),
                         asnumpy=np.asarray)
    monkeypatch.setattr(w, "_cp", lambda: cp)
    win = object.__new__(w.Window)
    from woof.hex.ad.compiled.dycore import PROG_KEYS
    win.x0 = {key: np.ones(2) for key in PROG_KEYS}
    attempts, freed, singles = [], [], []
    allocation = None

    def reverse(batch, *, tape_batch):
        nonlocal allocation
        start = batch[0]["seed"]
        attempts.append((start, len(batch), tape_batch))
        held = np.ones(1)
        allocation = weakref.ref(held)
        if len(batch) > 4:
            raise OutOfMemoryError()
        if start >= 4 and len(batch) > 1:
            try:
                raise OutOfMemoryError()
            except OutOfMemoryError as exc:
                raise RuntimeError("Reverse callback failed") from exc
        return list(batch)

    def release():
        gc.collect()
        assert allocation() is None  # a retry inside the handler would still hold the allocation
        freed.append(attempts[-1])

    def single(seed):
        assert all(np.array_equal(seed[key], np.zeros(2)) for key in PROG_KEYS)
        singles.append(seed["seed"])
        return seed

    monkeypatch.setattr(win, "_run_ad_batch", reverse)
    monkeypatch.setattr(win, "_release_failed_ad_batch", release)
    monkeypatch.setattr(win, "run_ad", single)
    seeds = [{"seed": i} for i in range(9)]
    assert [v["seed"] for v in win.run_ad_many(seeds, tape_batch=3)] == list(range(9))
    assert attempts == [(0, 9, 3), (0, 4, 1), (4, 4, 1), (4, 2, 1)]
    assert freed == [(0, 9, 3), (4, 4, 1), (4, 2, 1)]
    assert singles == list(range(4, 9))
    assert capsys.readouterr().out.count("out of card memory") == 3

    def unrelated(*args, **kwargs):
        raise RuntimeError("unhandled kernel")
    monkeypatch.setattr(win, "_run_ad_batch", unrelated)
    with pytest.raises(RuntimeError, match="unhandled kernel"):
        win.run_ad_many(seeds)

    def single_oom(seed):
        raise OutOfMemoryError("single seed")
    monkeypatch.setattr(win, "run_ad", single_oom)
    with pytest.raises(OutOfMemoryError, match="single seed"):
        win.run_ad_many(seeds[:1])

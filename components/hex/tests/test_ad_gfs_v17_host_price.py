# SPDX-License-Identifier: Apache-2.0
"""The host price of the gfs_v17 derivative doors (woof.hex.ad.gfs_v17_door.HOST) against the doors' own runs.

Host memory is read as the kernel counts it when it ends a process for memory: anonymous memory plus shared memory.
CUDA's pinned host buffers (the dynamics' reverse tape past its card share) are shared memory, so a price of
anonymous memory alone misses them.

THE BREAKAGE THIS PREVENTS (a benchmark run, 18 Dec 2026, a 96 GB card on a host of 63,760 MiB, no swap):
param-grad --suite gfs_v17, 60 km x1.163842, 2 steps, chunks of 2,048 columns, free card memory 97,312 MiB (the tape's
card share 14,596 MiB). The old table (15,600 MiB + 0.0555 MiB a cell-step) priced 42,880 MiB and the door admitted
the run; the kernel ended it in the dynamics' reverse with anon-rss 36,145,640 kB and shmem-rss 26,033,760 kB.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from woof.hex import ad_doors
from woof.hex.ad import gfs_v17_door as g

LEVELS = 55
MESHES = {"x1.10242": (10_242, 30_720), "x1.40962": (40_962, 122_880), "x1.163842": (163_842, 491_520)}

#: The 60 km 2-step kill (the kernel's own line on the box): anonymous and shared memory when it was ended, MiB. A
#: lower bound: the reverse was still running.
KILL_60KM = {"anon_mib": 36_145_640 / 1024, "shmem_mib": 26_033_760 / 1024, "free_mib": 97_312, "steps": 2,
             "host_total_mib": 65_290_340 // 1024}
#: The bar the fix was asked to clear at 60 km, 2 steps (62.1 GB: the kill's anon + shmem in kB / 10^6)
KILL_BAR_MIB = 62_100

#: The doors' runs, at the most anonymous + shared memory each held, read from /proc/PID/status of the door's process
#: (RssAnon + RssShmem) every 0.5 s, at 60 km every 1 s (the 0.7.12 host-price record).
#: 240 km and 120 km: a 32 GB card, rc/0.7.12 with the pinned-tape release over the 0.7.10 wheel, gpuwm 3.0.16,
#: GFS 2026-12-16 12Z, each read through its reverse and into the check's comparison forwards. 60 km: a 96 GB card, the
#: same code over the 0.7.11 wheel, gpuwm 3.0.17, GFS 2025-01-06 00Z. pg240-s2 was the first run in its caches
#: (compiling its reverse kernels); pg240-s2-cold emptied only CuPy's cache, and the door's own kernel caches kept it
#: warm; pg120-s2 ran out of card memory at the start of its reverse (a lower bound); sens240-s2 was ended in its check
#: by the node running out of memory. (run, door, mesh, steps, chunk, card free MiB, host offload, seed lanes,
#: anonymous MiB, shared MiB)
MEASURED = [
    ("at240-s1", "adjoint-test", "x1.10242", 1, 2048, 32149, False, 15, 16659, 214),
    ("pg240-s1", "param-grad", "x1.10242", 1, 2048, 32149, False, 1, 4699, 3278),
    ("pg240-s2", "param-grad", "x1.10242", 2, 2048, 28537, False, 1, 7194, 3370),
    ("pg240-s2-c1024", "param-grad", "x1.10242", 2, 1024, 32149, False, 1, 4687, 3278),
    ("pg240-s2-cold", "param-grad", "x1.10242", 2, 2048, 32149, False, 1, 3819, 3410),
    ("pg240-s2-warm", "param-grad", "x1.10242", 2, 2048, 32149, False, 1, 4915, 2719),
    ("sens240-s1", "sensitivity", "x1.10242", 1, 2048, 32149, False, 1, 4926, 3278),
    ("sens240-s2", "sensitivity", "x1.10242", 2, 2048, 32149, False, 1, 8567, 324),
    ("tl240-s1", "tangent", "x1.10242", 1, 2048, 32149, False, 1, 4776, 2442),
    ("tl240-s2", "tangent", "x1.10242", 2, 2048, 32149, False, 1, 4755, 3278),
    ("at120-s1", "adjoint-test", "x1.40962", 1, 2048, 32149, False, 1, 11646, 6624),
    ("pg120-s1", "param-grad", "x1.40962", 1, 2048, 32149, False, 1, 9248, 6496),
    ("pg120-s2", "param-grad", "x1.40962", 2, 2048, 32149, False, 1, 11277, 6758),
    ("pg120-s2-off", "param-grad", "x1.40962", 2, 2048, 32149, True, 1, 13153, 3828),
    ("sens120-s1", "sensitivity", "x1.40962", 1, 2048, 32149, False, 1, 9074, 6624),
    ("tl120-s1", "tangent", "x1.40962", 1, 2048, 32149, False, 1, 10943, 3428),
    ("box60-s1", "param-grad", "x1.163842", 1, 2048, 97312, False, 1, 33_410_228 / 1024, 25_575_008 / 1024),
]


def _parts(door, mesh, steps, free, offload=False, lanes=1):
    cells, edges = MESHES[mesh]
    return g.host_parts_mib(cells, edges, LEVELS, steps, batch_lanes=lanes, tape_card_mib=g.tape_card_share_mib(free),
                            offload=offload, door=door)


@pytest.mark.parametrize("point", MEASURED, ids=[p[0] for p in MEASURED])
def test_the_price_covers_each_measured_run_and_is_not_far_over_it(point):
    _, door, mesh, steps, _chunk, free, offload, lanes, anon, shmem = point
    cells, edges = MESHES[mesh]
    need = g.host_need_mib(cells, edges, LEVELS, steps, batch_lanes=lanes, tape_card_mib=g.tape_card_share_mib(free),
                           offload=offload, door=door)
    held = anon + shmem
    assert held <= need <= 1.5 * held + 2048
    assert _parts(door, mesh, steps, free, offload, lanes)["pinned"] * g.HOST["margin"] >= shmem   # its own part


def test_the_60km_kill_is_priced_over_what_it_held_and_over_that_host():
    """The 2-step kill is a lower bound: the new price must be over it, and over the whole host it ran on, so the
    door refuses that host before anything runs. It fails on the old table (42,880 MiB)."""
    cells, edges = MESHES["x1.163842"]
    share = g.tape_card_share_mib(KILL_60KM["free_mib"])
    assert share == 14_596
    need = g.host_need_mib(cells, edges, LEVELS, KILL_60KM["steps"], tape_card_mib=share)
    held = KILL_60KM["anon_mib"] + KILL_60KM["shmem_mib"]
    assert need > KILL_BAR_MIB > held
    assert need > KILL_60KM["host_total_mib"]
    parts = _parts("param-grad", "x1.163842", KILL_60KM["steps"], KILL_60KM["free_mib"])
    assert parts["process"] * g.HOST["margin"] >= KILL_60KM["anon_mib"]
    assert parts["pinned"] * g.HOST["margin"] >= KILL_60KM["shmem_mib"]
    # a card with less free memory keeps less of the tape and more of it on the host
    assert g.host_need_mib(cells, edges, LEVELS, 2, tape_card_mib=g.tape_card_share_mib(48_000)) > need
    assert g.host_need_mib(cells, edges, LEVELS, 2) >= g.host_need_mib(cells, edges, LEVELS, 2,
                                                                       tape_card_mib=g.TAPE_CARD_MIN_MIB)


def test_the_peak_is_the_larger_phase_not_their_sum():
    """The reverse gives its tape back before the check's forwards run: at 60 km, 1 step, the measured reverse
    (57,603 MiB) and check (43,015 MiB) are priced as the larger, and the tangent door keeps its pinned buffers."""
    parts = _parts("param-grad", "x1.163842", 1, 97_312)
    reverse = parts["process"] + parts["pinned"]
    check = parts["process"] + parts["check"] + parts["pinned_after"]
    assert g.host_peak_of(parts) == max(reverse, check) < reverse + parts["check"]
    assert reverse >= 33_410_228 / 1024 + 25_575_008 / 1024 and check >= 44_047_640 / 1024
    tangent = _parts("tangent", "x1.163842", 1, 97_312)
    assert tangent["pinned_after"] == tangent["pinned"] < parts["pinned"]


def test_what_the_small_size_check_holds_still_is_in_the_price():
    """The binary64 forwards of sensitivity and param-grad keep the microphysics' switches and the radiation's cloud sub-columns of every step.
    THE BREAKAGE THIS PREVENTS: priced by the cell alone, a 15-step window at 120 km declared about 1,800 MiB less than its
    check holds, and a machine with just that much free would have run out after the reverse had finished."""
    cells, edges = MESHES["x1.40962"]
    held_240km_2_steps = 79.0                                # MiB, measured on a 16 GB card, 10,242 columns
    for steps in (2, 15):
        sens, pg, other = (_parts(door, "x1.40962", steps, 32_149, True) for door in ("sensitivity", "param-grad", "adjoint-test"))
        assert pg == sens
        extra = sens["check"] - other["check"]
        assert extra >= held_240km_2_steps / 10_242 / 2 * cells * steps + 440 * 4 / 2**20 * cells * -(-steps // 5)
        assert all(sens[k] == other[k] for k in ("pinned", "pinned_after", "lanes"))
    reverse = sens["process"] + sens["pinned"]
    check = sens["process"] + sens["check"] + sens["pinned_after"]
    assert g.host_peak_of(sens) == check > reverse            # at 15 steps the check is the peak
    assert g.host_need_mib(cells, edges, LEVELS, 15, offload=True, door="sensitivity") \
        == g.host_need_mib(cells, edges, LEVELS, 15, offload=True, door="param-grad")


def test_the_old_table_admitted_the_kill(monkeypatch):
    """The bar above tells the tables apart: anonymous memory alone (the old table) prices the 60 km run under
    what it held when the kernel ended it."""
    cells, edges = MESHES["x1.163842"]
    old = dict.fromkeys(g.HOST, 0.0)
    old.update({"fixed_mib": 15600.0, "mib_per_cell_step": 0.0555, "margin": 1.0})
    monkeypatch.setattr(g, "HOST", old)
    assert g.host_need_mib(cells, edges, LEVELS, 2, tape_card_mib=14_596) == 42_880
    assert 42_880 < KILL_60KM["anon_mib"] + KILL_60KM["shmem_mib"] < KILL_BAR_MIB


def _run_args(tmp_path, mesh="x1.40962", steps=2):
    import argparse
    return argparse.Namespace(mesh=mesh, out=tmp_path, steps=steps, dt=720, chunk_cols=None, card="0")


def _door(monkeypatch, tmp_path, mesh, free, avail, admitted):
    from datetime import datetime
    from woof.hex.ad import rows
    cells, edges = MESHES[mesh]
    monkeypatch.setattr(rows, "find_mesh", lambda *a: {"mesh": mesh, "grid": tmp_path})
    monkeypatch.setattr(rows, "mesh_facts", lambda *a: {"cells": cells, "edges": edges, "levels": LEVELS})
    monkeypatch.setattr(g, "resolve_case", lambda *a: {"init": tmp_path, "start_time": datetime(2026, 12, 16, 12)})
    monkeypatch.setattr(ad_doors, "refuse_no_local_gpu", lambda: None)
    monkeypatch.setattr(ad_doors, "card_of", lambda a: "0")
    monkeypatch.setattr(g, "card_resident_threads", lambda card: 261_120)
    monkeypatch.setattr(ad_doors, "total_mib", lambda card: 97_887)
    monkeypatch.setattr(g, "card_free_mib", lambda card: free)
    monkeypatch.setattr(ad_doors, "host_available_mib", lambda: avail)
    monkeypatch.setattr(ad_doors, "admit_card", lambda card, need, wait: admitted.append(need))
    monkeypatch.delenv(g.OFFLOAD_ENV, raising=False)
    monkeypatch.delenv(g.FAST_AD_ENV, raising=False)
    monkeypatch.delenv("WOOF_HEX_CARD_SHARE_MIB", raising=False)


def test_the_door_refuses_a_host_too_small_by_name_before_it_waits_for_the_card(monkeypatch, tmp_path, capsys):
    """The 60 km window on the kill's host: refused for host memory, naming the pinned part, before any wait for
    the card; with the host it needs, admitted, and its receipt price states the parts."""
    admitted: list = []
    _door(monkeypatch, tmp_path, "x1.163842", 97_312, KILL_60KM["host_total_mib"], admitted)
    with pytest.raises(ad_doors.HostMemoryError) as err:
        g.Run(_run_args(tmp_path, "x1.163842"), "param-grad")
    said = str(err.value)
    assert "MiB of host memory" in said and "pinned host memory" in said and "14,596 MiB card share" in said
    assert f"{KILL_60KM['host_total_mib']:,} MiB available" in said and said.endswith("Nothing ran")
    # a card with less free memory than the window needs is waited for, but only once the host has been judged
    monkeypatch.setattr(g, "card_free_mib", lambda card: 80_000)
    monkeypatch.setenv(g.OFFLOAD_ENV, "0")
    with pytest.raises(ad_doors.HostMemoryError, match="12,000 MiB card share"):
        g.Run(_run_args(tmp_path, "x1.163842"), "param-grad")
    assert admitted == []
    monkeypatch.setattr(g, "card_free_mib", lambda card: 97_312)
    monkeypatch.delenv(g.OFFLOAD_ENV)
    need = g.host_need_mib(*MESHES["x1.163842"], LEVELS, 2, tape_card_mib=14_596)
    monkeypatch.setattr(ad_doors, "host_available_mib", lambda: need)
    run = g.Run(_run_args(tmp_path, "x1.163842"), "param-grad")
    assert run.host_need == run.price["host_need_mib"] == need
    assert run.price["ad_tape_card_share_mib"] == 14_596
    assert sum(run.price["host_parts_mib"].values()) >= need
    assert f"host about {need:,} MiB" in capsys.readouterr().out


@pytest.mark.parametrize("free, steps, chunk", [(32_149, 15, 2048), (97_312, 15, 2048), (24_100, 3, 2048), (23_864, 3, 1024), (24_100, None, 2048)])
def test_the_command_takes_the_route_and_the_chunk_of_the_run(monkeypatch, tmp_path, capsys, free, steps, chunk):
    """A card of 96 GB runs the window as the 32 GB card did: host offload, that card's share of the tape, each large tape given back."""
    _door(monkeypatch, tmp_path, "x1.40962", free, 200_000, [])
    for word in (g.DAMPED_ENV, g.PRESET_ENV, g.DAMPED_BY_DOOR_ENV, g.KEEP_TAPES_ENV):
        monkeypatch.setenv(word, "x")          # so that what the door sets is taken back after the test
        monkeypatch.delenv(word)
    args = _run_args(tmp_path, steps=steps)
    args.window_rule, args.metric = True, "ps"
    run = g.Run(args, "sensitivity")
    assert (run.steps, run.chunk, run.offload) == (steps or 3, chunk, True) and "as it was run" in capsys.readouterr().out
    assert run.tape_card_mib == g.tape_card_share_mib(min(free, g.RUN_CARD_MIB)) and g.os.environ[g.KEEP_TAPES_ENV] == "0"
    assert run.need_mib <= free and bool(g.os.environ.get(g.DAMPED_ENV)) is (steps == 15)


def test_cgroup_room_is_the_least_left_under_any_limit_above(tmp_path):
    root = tmp_path / "cg"
    (root / "a" / "b").mkdir(parents=True)
    (tmp_path / "self").write_text("0::/a/b\n")
    (root / "a" / "b" / "memory.max").write_text("max\n")
    (root / "a" / "memory.max").write_text(f"{10 * 2**30}\n")
    (root / "a" / "memory.current").write_text(f"{6 * 2**30}\n")
    # page cache is reclaimed before the kernel ends a process; shared memory (pinned host buffers) counts in file
    # and is not
    (root / "a" / "memory.stat").write_text(f"anon {3 * 2**30}\nfile {2 * 2**30}\nshmem {2**30}\n")
    assert ad_doors.cgroup_room_mib(tmp_path / "self", root) == 5 * 1024
    (root / "a" / "b" / "memory.max").write_text(f"{3 * 2**30}\n")
    (root / "a" / "b" / "memory.current").write_text(f"{2 * 2**30}\n")
    (root / "a" / "b" / "memory.stat").write_text(f"file {2**30}\nshmem {2**30}\n")
    assert ad_doors.cgroup_room_mib(tmp_path / "self", root) == 1024
    (root / "a" / "memory.max").write_text("max\n")
    (root / "a" / "b" / "memory.max").write_text("max\n")
    assert ad_doors.cgroup_room_mib(tmp_path / "self", root) is None
    assert ad_doors.cgroup_room_mib(tmp_path / "absent", root) is None


def test_available_host_memory_is_no_more_than_the_cgroup_leaves(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a door in a container or a pool lease read the machine's MemAvailable and was
    admitted for memory its limit does not give it."""
    if not Path("/proc/meminfo").exists():
        pytest.skip("no /proc/meminfo here")
    free = ad_doors.host_available_mib()
    monkeypatch.setattr(ad_doors, "cgroup_room_mib", lambda: 1000)
    held = int(ad_doors._SESSION_HELD["host"])
    assert ad_doors.host_available_mib() == min(free - held, 1000) + held
    monkeypatch.setattr(ad_doors, "cgroup_room_mib", lambda: None)
    assert ad_doors.host_available_mib() > free - 4096    # MemAvailable alone: no less than with the limits


def test_the_door_gives_a_first_runs_compiles_only_what_is_free_past_the_window(monkeypatch, tmp_path, capsys):
    """THE BREAKAGE THIS PREVENTS (120 km, sensitivity, 15 steps, host offload, 24 cores, 19 Dec 2026): the price counts
    the door's own process, then 50,555 MiB; a first run's compile workers held 51,298 MiB more and the run's processes
    reached 98,857 MiB together on a machine of 126,204. The door now gives the compiles what is free past its price,
    says so, and the pool keeps to it (woof.hex.compile_memory)."""
    from woof.hex import compile_memory
    monkeypatch.setattr(compile_memory, "_held_for_run", {"mib": 0})
    monkeypatch.delenv(compile_memory.MEMORY_ENVIRONMENT, raising=False)
    monkeypatch.setattr(g, "spill_need_mib", lambda *a: 1)            # the disk is another test's subject
    for avail in (80_000, 110_000, 60_000):
        _door(monkeypatch, tmp_path, "x1.40962", 32_149, avail, [])
        monkeypatch.setenv(g.OFFLOAD_ENV, "1")
        door = g.Run(_run_args(tmp_path, steps=15), "sensitivity")
        assert door.host_need == door.price["host_need_mib"] == 52_311
        compiles = door.price["host_kernel_compile_max_mib"]
        assert compiles == min(avail // 2, avail - 52_311 - compile_memory.MARGIN_MIB) > 0
        assert door.host_need + compiles < avail
        monkeypatch.setattr(compile_memory, "available_mib", lambda avail=avail: avail)
        assert compile_memory.budget_mib() == compiles                  # what the pool will read in this process
        assert f"up to {compiles:,} MiB more while a first run compiles its kernels" in capsys.readouterr().out

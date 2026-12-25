"""The first run's kernel compile is visible: the door that pays it and the
event that shows it.

`woof warm-kernels` compiles the forecast kernels into the kernel cache
ahead of the first forecast; the loader publishes each module it really
compiles, and `woof run-plan` relays those as ``kernel_compile_progress``
warnings a page can show.  These tests hold the CPU half; the door itself
was run on a card (see CHANGELOG.md 2.8.0).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof import kernel_compile_notice as notice
from woof import progress


def test_nothing_is_measured_or_published_when_no_run_is_watching(
        tmp_path, monkeypatch):
    monkeypatch.setenv(notice.CUPY_CACHE_ENV, str(tmp_path))
    assert not progress.event_sinks_installed()
    with notice.observe_module_compile("woof.core.kernels:any"):
        (tmp_path / "entry").write_bytes(b"x")


def test_a_compile_is_published_and_a_cache_load_is_not(tmp_path,
                                                        monkeypatch):
    monkeypatch.setenv(notice.CUPY_CACHE_ENV, str(tmp_path))
    seen = []
    with progress.event_sink(lambda event, **fields: seen.append(
            (event, fields))):
        with notice.observe_module_compile("woof.core.kernels:first"):
            (tmp_path / "compiled-1").write_bytes(b"x")
        with notice.observe_module_compile("woof.core.kernels:cached"):
            pass
        with notice.observe_module_compile("woof.core.kernels:second"):
            (tmp_path / "compiled-2").write_bytes(b"x")
            (tmp_path / "compiled-3").write_bytes(b"x")
    assert [event for event, _ in seen] == ["warning", "warning"]
    first, second = (fields for _, fields in seen)
    assert first["code"] == notice.COMPILE_PROGRESS_CODE
    assert first["message"] == "compiling GPU kernels"
    assert first["module"] == "woof.core.kernels:first"
    assert first["cache_entries_written"] == 1
    assert second["module"] == "woof.core.kernels:second"
    assert second["cache_entries_written"] == 2
    assert second["modules_compiled"] == first["modules_compiled"] + 1
    assert second["compile_seconds"] >= first["compile_seconds"]


def test_a_module_served_from_prebuilt_images_is_not_published_as_a_compile(tmp_path, monkeypatch):
    """3.0.8 round 4: a served image is written to the cache too, so counting cache files published
    "compiling GPU kernels" for every module the prebuilt images served (row 7, TEMPO).  With the image bridge's
    compile counter on CuPy's NVRTC route, a module is published only when its own thread's requests reached NVRTC."""
    import sys
    import threading
    import types

    from woof import kernel_aot

    def nvrtc(*args, **kwargs):
        return b"cubin", None
    compiler = types.SimpleNamespace(_compile_using_nvrtc_no_warning=nvrtc)
    monkeypatch.setitem(sys.modules, "cupy.cuda.compiler", compiler)
    assert kernel_aot.bridge_counts() is None
    kernel_aot._install_compile_counter(compiler)
    kernel_aot._install_compile_counter(compiler)  # once per process
    assert compiler._compile_using_nvrtc_no_warning.__wrapped__ is nvrtc
    monkeypatch.setattr(kernel_aot, "_EVENTS", [])
    monkeypatch.setenv(notice.CUPY_CACHE_ENV, str(tmp_path))
    elsewhere = lambda: threading.Thread(target=compiler._compile_using_nvrtc_no_warning, args=("x",))
    seen = []
    with progress.event_sink(lambda event, **fields: seen.append(fields)):
        with notice.observe_module_compile("woof.core.kernels:served"):
            kernel_aot.mark("aot", "nvrtc.direct.served", 0.01)
            kernel_aot.mark("jit", "cupy.cache.fell-through-to-the-disk-cache", 0.01)  # a verdict, not a compile
            (tmp_path / notice.DIRECT_NVRTC_SUBDIR).mkdir()
            (tmp_path / notice.DIRECT_NVRTC_SUBDIR / "served-image").write_bytes(b"x")
        with notice.observe_module_compile("woof.core.kernels:compiled"):
            kernel_aot.mark("aot", "nvrtc.direct.half", 0.01)
            other = elsewhere(); other.start(); other.join()  # another thread's compile is not this module's
            compiler._compile_using_nvrtc_no_warning("source")
            kernel_aot.count_compile()  # a kernel-plan compile worker's
            (tmp_path / "compiled").write_bytes(b"x")
        with notice.observe_module_compile("woof.core.kernels:neighbour"):
            other = elsewhere(); other.start(); other.join()
            (tmp_path / "written-by-the-other-thread").write_bytes(b"x")
    assert [fields["module"] for fields in seen] == ["woof.core.kernels:compiled"]
    assert seen[0]["message"] == "compiling GPU kernels"
    assert seen[0]["nvrtc_requests"] == 2 and seen[0]["prebuilt_images_loaded"] == 1


def test_the_cache_is_scanned_again_only_after_its_directory_changed(
        tmp_path, monkeypatch):
    """A warm cache holds tens of thousands of entries and every module load
    counts it twice: the count is kept until the directory's mtime moves."""
    import os
    import time
    (tmp_path / "a").write_bytes(b"x")
    old = time.time_ns() - 60_000_000_000
    os.utime(tmp_path, ns=(old, old))
    scans = []
    real = os.scandir
    monkeypatch.setattr(notice.os, "scandir",
                        lambda path: scans.append(path) or real(path))
    assert notice._cache_file_count(tmp_path) == 1
    assert notice._cache_file_count(tmp_path) == 1
    assert len(scans) == 1
    (tmp_path / "b").write_bytes(b"x")
    os.utime(tmp_path, ns=(old + 10_000_000_000,) * 2)   # whole seconds: any clock moves
    assert notice._cache_file_count(tmp_path) == 2
    assert len(scans) == 2
    # a directory written in the last two seconds is counted every time
    (tmp_path / "c").write_bytes(b"x")
    os.utime(tmp_path)
    assert notice._cache_file_count(tmp_path) == 3
    assert notice._cache_file_count(tmp_path) == 3
    assert len(scans) == 4
    assert notice._cache_file_count(tmp_path / "missing") == 0


def test_run_plan_relays_the_compile_as_a_declared_warning(tmp_path,
                                                          monkeypatch):
    from woof import runplan

    assert notice.COMPILE_PROGRESS_CODE in runplan.WARNING_CODES
    monkeypatch.setenv(notice.CUPY_CACHE_ENV, str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    stream = runplan.EventStream(tmp_path / "events.jsonl", mirror=None)
    observer = runplan.RunObserver(stream)
    observer.enter_stage("initialize")
    with runplan._kernel_compile_relay(observer):
        with notice.observe_module_compile("woof.core.kernels:ysu"):
            (tmp_path / "cache" / "entry").write_bytes(b"x")
        progress.emit_event("warning", code="preparation_progress",
                            message="not this relay's")
    stream.close()
    records = [record for record in runplan.read_events(
        tmp_path / "events.jsonl") if record["event"] == "warning"]
    assert len(records) == 1, records
    record = records[0]
    assert record["code"] == notice.COMPILE_PROGRESS_CODE
    assert record["message"] == "compiling GPU kernels"
    assert record["stage"] == "initialize"
    assert record["module"] == "woof.core.kernels:ysu"


def test_the_loader_compiles_through_the_observer():
    """Every loader site compiles through it, so every get_kernel is seen.

    The sites are load_module, the no-FMA site (the CLM lake and, since
    01402fcb1, the YSU, Shin-Hong and MYNN oracle units), the integer-define
    tier and, since 01402fcb1, the integer-define tier of a no-FMA unit
    (the gsd_41 MYNN generation), and the SLUCM/BEP no-FTZ site (the WRF
    4.8 urban water balance, golden/wrf-fixes): each RawModule the loader
    builds is observed beside its compile, the KEPS --maxrregcount=112 load
    (530f9e4668) as well.
    """

    source = (Path(__file__).resolve().parents[1] / "woof" / "core"
              / "kernels" / "__init__.py").read_text(encoding="utf-8")
    sites = source.count("cp.RawModule(")
    assert sites == 6
    assert source.count("_compile_observed(mod, ") == sites
    assert "mod.compile()" not in source


def test_warm_kernels_is_a_door_and_defaults_to_the_sources_defaults():
    from woof import physics_menu
    from woof.cli import build_parser
    from woof.warm_kernels import default_profiles, warm_kernels_main

    args = build_parser().parse_args(["warm-kernels", "--json"])
    assert args.func is warm_kernels_main
    profiles = default_profiles()
    assert len(profiles) == len(set(profiles)) >= 1
    # Every default a plain run can bind: each source's own, and the
    # suite each grid-spacing row gives a source that admits it, since a
    # plain sub-km forecast binds that row.
    expected = {physics_menu.default_profile_for(source)
                for source in physics_menu.registered_sources()} - {None}
    expected |= {physics_menu.default_profile_for(source, row["finest_dx_below_m"] / 2
                                                  if "finest_dx_below_m" in row else
                                                  row["finest_dx_at_or_above_m"])
                 for source in physics_menu.registered_sources()
                 for row in physics_menu.SPACING_DEFAULTS} - {None}
    expected |= {physics_menu.default_profile_for(source, 12000.0)
                 for source in physics_menu.registered_sources()} - {None}
    assert set(profiles) == expected
    # A row that gives way for every source (spacing_default_rows) binds
    # nowhere, so its kernels are not warmed.
    bound = {row["profile_id"] for source in physics_menu.registered_sources()
             for row in physics_menu.spacing_default_rows(source) if row["admitted"]}
    assert bound & {row["profile_id"] for row in physics_menu.SPACING_DEFAULTS} <= set(profiles)


# ---------------------------------------------------------------------------
# --all-profiles: every shipped suite warms, and the exit code means what
# failed.  The card half was run on an RTX 5090: 28 of 28 profiles
# warmed, exit 0, where 2.8.0 exited 1 at the first suite with no
# longwave scheme.  These hold the CPU half with stand-ins for the device.


def _stand_in_cupy(monkeypatch):
    import sys
    import types

    runtime = types.SimpleNamespace(
        deviceSynchronize=lambda: None,
        getDeviceProperties=lambda device: {"name": b"stand-in card"})
    cuda = types.SimpleNamespace(runtime=runtime,
                                 Device=lambda *a: types.SimpleNamespace(id=0))
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(cuda=cuda))


def test_every_shipped_profile_hands_initialize_physics_a_longwave_it_accepts(
        monkeypatch):
    """The 13 suites with no longwave scheme were refused on 2.8.0.

    Their synthetic column had no downward longwave source, and
    initialize_physics refuses to invent one ("downward longwave (GLW)
    has no source"), so `woof warm-kernels --all-profiles` stopped at
    the first of them.  The stand-in below runs the ENGINE'S OWN guard
    over exactly what the door hands initialize_physics.
    """

    from woof import physics_menu, warm_kernels
    from woof.config import radiation_scheme_ids
    from woof.core import dycore, grid, moist
    from woof.core import physics as core_physics
    from woof.physics_compat import DECLARED_CONSTANT_GLW_WM2

    _stand_in_cupy(monkeypatch)
    monkeypatch.setattr(grid, "make_vertical_coord", lambda *a, **k: "coord")
    monkeypatch.setattr(grid, "make_base_state", lambda *a, **k: "base")
    monkeypatch.setattr(moist, "init_moist_balanced", lambda *a, **k: "state")
    monkeypatch.setattr(dycore, "step", lambda state, cfg, **kwargs: None)
    handed = []

    def initialize_physics(state, cfg, **kwargs):
        longwave, shortwave = radiation_scheme_ids(cfg)
        glw, provenance = core_physics._resolve_initial_glw(
            kwargs.get("glw"), ra_lw_physics=longwave,
            radiation_active=bool(longwave or shortwave),
            sf_surface_physics=int(cfg.sf_surface_physics))
        handed.append((kwargs.get("glw"), provenance, longwave))

    monkeypatch.setattr(core_physics, "initialize_physics", initialize_physics)

    declared = 0
    for profile in physics_menu.shipped_profiles():
        handed.clear()
        said = warm_kernels._run_profile(profile,
                                         warm_kernels.DEFAULT_LEVELS)
        (glw, provenance, longwave), = handed
        if longwave:
            # A suite with a longwave scheme is handed nothing: its
            # scheme writes GLW, and a number here would only pre-fill it.
            assert glw is None and provenance == "scheme", profile
        elif provenance == "declared":
            assert glw == DECLARED_CONSTANT_GLW_WM2, profile
            assert "declared constant" in said, profile
            declared += 1
    from woof.domain_wizard import profile_switches
    from types import SimpleNamespace
    assert declared == sum(not radiation_scheme_ids(SimpleNamespace(**profile_switches(profile)))[0]
                           for profile in physics_menu.shipped_profiles())


def _cold_profile_cache(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from woof import physics_menu

    _stand_in_cupy(monkeypatch)
    monkeypatch.setattr(notice, "current_compute_capability", lambda: "120")
    monkeypatch.setattr(notice, "cupy_kernel_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(notice, "scan_kernel_cache", lambda cache: (0, 0))
    monkeypatch.setattr(notice, "kernel_cache_state",
                        lambda cache, **k: SimpleNamespace(
                            entries_for_capability=0))
    return physics_menu.shipped_profiles()


def test_all_profiles_exits_by_what_failed_and_runs_past_it(
        monkeypatch, tmp_path, capsys):
    from woof import warm_kernels
    from woof.cli import build_parser

    profiles = _cold_profile_cache(monkeypatch, tmp_path)
    ran = []

    def run(profile, levels):
        ran.append(profile)
        return "computed by ra_lw_physics=4"

    monkeypatch.setattr(warm_kernels, "_run_profile", run)
    args = build_parser().parse_args(["warm-kernels", "--all-profiles", "--json"])
    assert warm_kernels.warm_kernels_main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["failed"] == []
    assert [row["profile"] for row in report["profiles"]] == list(profiles)

    refused = profiles[1]

    def run_one_refused(profile, levels):
        ran.append(profile)
        if profile == refused:
            raise ValueError("stand-in refusal of this suite")
        return "computed by ra_lw_physics=4"

    ran.clear()
    monkeypatch.setattr(warm_kernels, "_run_profile", run_one_refused)
    assert warm_kernels.warm_kernels_main(args) == 1
    report = json.loads(capsys.readouterr().out)
    # The pass went on past the refused suite and named it.
    assert ran == list(profiles)
    assert report["failed"] == [{"profile": refused,
                                 "error": "stand-in refusal of this suite"}]
    assert len(report["profiles"]) == len(profiles) - 1


def test_a_profile_reading_an_unstaged_table_is_named_and_the_pass_goes_on(
        monkeypatch, tmp_path, capsys):
    """An install that has not run `woof fetch-tables` has no Thompson
    tables, and the loader raises FileNotFoundError.  That stopped the
    whole pass with a traceback at the first Thompson suite; it is a
    property of the suites that read the table, not of the card."""

    from woof import warm_kernels
    from woof.cli import build_parser

    profiles = _cold_profile_cache(monkeypatch, tmp_path)
    unstaged = profiles[0]
    ran = []

    def run(profile, levels):
        ran.append(profile)
        if profile == unstaged:
            raise FileNotFoundError(
                "missing Thompson table asset /stand-in/qr_acr_qg_V4.dat")
        return "computed by ra_lw_physics=4"

    monkeypatch.setattr(warm_kernels, "_run_profile", run)
    args = build_parser().parse_args(["warm-kernels", "--all-profiles", "--json"])
    assert warm_kernels.warm_kernels_main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert ran == list(profiles)
    assert report["failed"] == [{
        "profile": unstaged,
        "error": "missing Thompson table asset /stand-in/qr_acr_qg_V4.dat",
        "remedy": warm_kernels.MISSING_ASSET_REMEDY}]
    assert "woof fetch-tables" in warm_kernels.MISSING_ASSET_REMEDY
    assert len(report["profiles"]) == len(profiles) - 1


# ---------------------------------------------------------------------------
# Side by side: `warm-kernels` held ONE core for 186 s+ warming an image on
# an RTX PRO 6000 box (2026-10-16) because every profile compiled after the
# last.  The profiles now warm in parallel worker processes; the report keeps
# the requested order and the same failure handling.  Threads stand in for
# the spawned processes here (a stand-in cannot reach a spawned child).


def _side_by_side(monkeypatch, tmp_path, worker):
    import concurrent.futures
    from types import SimpleNamespace

    from woof import compile_memory
    from woof import kernel_compile_notice as notice
    from woof import warm_kernels

    _stand_in_cupy(monkeypatch)
    monkeypatch.setattr(notice, "current_compute_capability", lambda: "120")
    monkeypatch.setattr(notice, "cupy_kernel_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(notice, "scan_kernel_cache", lambda cache: (0, 0))
    monkeypatch.setattr(notice, "kernel_cache_state",
                        lambda cache, **k: SimpleNamespace(entries_for_capability=0))
    monkeypatch.setattr(warm_kernels, "profile_workers", lambda count: 3)
    monkeypatch.setattr(warm_kernels, "_profile_worker", worker)

    class Threads(concurrent.futures.ThreadPoolExecutor):
        def __init__(self, workers, mp_context=None, initializer=None, initargs=()):
            assert mp_context.get_start_method() == "spawn"  # CUDA cannot fork
            # the profiles' compile pools share one host-memory budget
            assert initializer is compile_memory.share_between and initargs == (workers,)
            super().__init__(workers)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Threads)
    return warm_kernels


def test_profiles_warm_side_by_side_and_report_in_order(monkeypatch, tmp_path):
    import threading

    names = ("a", "b", "c", "d")
    inside, peak, lock = [0], [0], threading.Lock()
    gate = threading.Barrier(3, timeout=5)

    def worker(profile, levels):
        with lock:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        if profile != "d":
            gate.wait()  # three profiles are inside at once
        with lock:
            inside[0] -= 1
        if profile == "b":
            return {"profile": profile, "refused": "stand-in refusal", "seconds": 0.1, "direct_events": []}
        return {"profile": profile, "longwave": "computed by ra_lw_physics=4", "seconds": 0.1,
                "direct_events": [], "nvrtc_compiles": 7}

    warm_kernels = _side_by_side(monkeypatch, tmp_path, worker)
    report = warm_kernels.warm_kernels(names)
    assert peak[0] == 3 and report["workers"] == 3
    assert [row["profile"] for row in report["profiles"]] == ["a", "c", "d"]
    assert all(row["kernels_compiled"] == 7 for row in report["profiles"])
    assert report["failed"] == [{"profile": "b", "error": "stand-in refusal"}]


def test_a_device_fault_in_one_worker_stops_the_pass(monkeypatch, tmp_path):
    def worker(profile, levels):
        if profile == "b":
            return {"profile": profile, "fatal": "b: CUDARuntimeError: stand-in", "seconds": 0.1,
                    "direct_events": []}
        return {"profile": profile, "longwave": "x", "seconds": 0.1, "direct_events": []}

    warm_kernels = _side_by_side(monkeypatch, tmp_path, worker)
    with pytest.raises(RuntimeError, match="CUDARuntimeError: stand-in"):
        warm_kernels.warm_kernels(("a", "b", "c"))


def test_one_profile_or_no_card_answer_keeps_the_single_pass(monkeypatch):
    from woof import warm_kernels

    _stand_in_cupy(monkeypatch)  # the stand-in card answers no memory query
    assert warm_kernels.profile_workers(1) == 1
    assert warm_kernels.profile_workers(28) == 1


@pytest.fixture(autouse=True)
def _a_compiler_no_bridge_has_counted(request, monkeypatch):
    """The two tests named here judge a module by the cache files it writes, as on a compiler no image bridge counted.

    THE BREAKAGE THIS PREVENTS (3.0.16 Stage 1): another test file on the worker had put the image bridge's counter on
    CuPy's NVRTC route, so their modules, which write cache files and compile nothing, were published as nothing.
    It stands last in the file so that no line a record anchors moves."""
    if request.node.name in ("test_a_compile_is_published_and_a_cache_load_is_not",
                             "test_run_plan_relays_the_compile_as_a_declared_warning"):
        from woof import kernel_aot
        monkeypatch.setattr(kernel_aot, "bridge_counts", lambda: None)

"""Digital-filter initialization on the single-domain forecast route.

The breakage these prevent: ``woof go`` on one domain with ``dfi_opt = 1``
in [shared] ran no digital filter and said nothing.  The single-domain
runner (woof.prepared_single_domain_forecast) had no DFI call, while the
domain-tree runner and the case-data route call
:func:`woof.core.dfi_initialization.initialize_tree`.  Reproduced on
rrfs-ens-hi m001 2026-12-08T06, 3 km 132 x 106, dfi_fwdstop_seconds = 450:
no DFI phase in progress.jsonl, and history f00-f03 the same bytes as the
run without ``dfi_opt``.

The census below is the wider guard: every option a forecast runner acts on
by name (the tree runner, the case-data route) is either acted on by the
single-domain runner too, or named here with the shared module that acts
on it for a one-domain run, or named as meaningless on one domain.  A new
runner-level option that the single route drops fails here, by name.

CPU only; no device, no source data.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "woof" / "prepared_single_domain_forecast.py"
TREE = ROOT / "woof" / "prepared_domain_tree_forecast.py"
CASE_DATA = ROOT / "woof" / "runtime.py"

POINT = (16.38581807563628, -123.76623740203063)
CYCLE = "2026091112"


def _read_names(path: Path, function: str | None = None) -> set[str]:
    """Attribute names (and getattr/hasattr string names) a module reads."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if function is not None:
        tree = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == function)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif (isinstance(node, ast.Call)
              and getattr(node.func, "id", None) in ("getattr", "hasattr")
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)):
            names.add(node.args[1].value)
    return names


def _acts_on(path: Path, name: str) -> bool:
    """Whether a module reads ``name``: as an attribute or as a table key."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return name in _read_names(path) or any(
        isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
        and node.slice.value == name for node in ast.walk(tree)) or any(
        isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant)
        and node.left.value == name for node in ast.walk(tree))


def _calls(path: Path, function: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == function)
    return {getattr(node.func, "id", getattr(node.func, "attr", None))
            for node in ast.walk(body) if isinstance(node, ast.Call)}


@pytest.mark.parametrize("path,function", [
    (SINGLE, "run_prepared_forecast"),
    (TREE, "run_prepared_tree"),
    (CASE_DATA, "_run_built_experiment"),
])
def test_every_forecast_route_that_accepts_dfi_opt_runs_the_filter(path, function):
    """Red on e-prep bccd3f91aa / 5aaa04b94b: the single-domain runner had no call."""
    assert "dfi_opt" in _read_names(path, function)
    assert "initialize_tree" in _calls(path, function), (
        f"{path.name}:{function} reads dfi_opt but never runs the digital filter")


# Options that a forecast runner reads by name (woof/prepared_domain_tree_
# forecast.py, woof/runtime.py) and the single-domain runner does not, each
# with the module that acts on it for a one-domain run.  The tree runner's
# own read is then a receipt line or a nest-only step, not the option's
# effect.  The test checks that the named module reads the option.
ACTED_ON_IN_SHARED_CODE = {
    "bldt": ("woof/core/physics.py", "PhysicsDriver's STEPBL calendar; runtime's read is the retired compatibility integrator"),
    "diff_opt": ("woof/core/dycore.py", "the diffusion option; the tree runner's read is a nest born mid-run"),
    "polar": ("woof/core/dycore.py", "the polar boundary; the tree runner's read is a nest born mid-run"),
    "sst_update": ("woof/core/physics.py", "the surface update; the tree runner's read is its WRF-file door's choice of tiles"),
    "do_avgflx_em": ("woof/core/model.py", "execute_experiment's history alarm; runtime's read is the retired compatibility integrator"),
    "ifire": ("woof/core/model.py", "execute_experiment's fire history; runtime's read is the retired compatibility integrator"),
    "dfi_write_filtered_input": ("woof/core/dfi_output.py", "DfiOutput.initialized, reached through initialize_tree"),
    "history_begin_s": ("woof/core/clock.py", "_history_window_ticks"),
    "history_end_s": ("woof/core/clock.py", "_history_window_ticks"),
    "nwp_diagnostics": ("woof/core/model.py", "impose_history_window(*clock.history_window()): the maxima restart at the frame times"),
    "afwa_diag_opt": ("woof/core/model.py", "impose_history_window(*clock.history_window()): the maxima restart at the frame times"),
    "obs_nudge_opt": ("woof/core/physics.py", "initialize_physics attaches observation nudging; the tree runner's read adds its receipt to report.json"),
    "opt_alb": ("woof/core/noahmp_radiation.py", "Noah-MP albedo; the tree runner's read adds the snow papers' identity to report.json"),
    "o3input": ("woof/core/radiation_composition.py", "radiation ozone input; runtime's read builds a nest's radiation adapter"),
    "ra_sw_physics": ("woof/core/physics.py", "radiation selector; runtime's read is the case-data physics set-up"),
    "sf_surface_mosaic": ("woof/core/physics.py", "land mosaic; runtime's read is the case-data physics set-up"),
    "sf_urban_physics": ("woof/core/physics.py", "urban selector; runtime's read is the case-data physics set-up"),
    "surface_radiation_policy": ("woof/core/physics.py", "runtime's read is the resolved-configuration report"),
    "constant_glw_wm2": ("woof/ingest/case_store.py", "the single route asks woof.runtime.declared_constant_glw, which reads it"),
    "map_proj": ("woof/ingest/hrrr_target.py", "projection is fixed by the preparation; runtime's reads are its static build and config report"),
    "physics_mode": ("woof/experiment.py", "resolved into the governed keys when the experiment loads; the tree runner's read is its receipt"),
    "flag_sm_adj": ("woof/gfs_direct.py", "RUC's soil start (woof/ingest/ruc_soil.py), written by each source's preparation; runtime's read is the case-data start"),
    "terrain_clock": ("woof/terrain_clock.py", "the single route reads the seal's physics_receipt['terrain_clock']"),
}
# Options with no meaning on a one-domain run: nests, their birth, motion,
# feedback and smoothing.
NEST_ONLY = {
    "nest_microphysics_transition", "relocation", "smooth_option", "follow",
    "spawn", "chem_sets", "blend_width", "smooth_cg_topo",
}


def _option_names():
    from woof.config import RunConfig
    from woof.experiment import DomainConfig, ExperimentConfig
    return {f.name for cls in (RunConfig, DomainConfig, ExperimentConfig)
            for f in dataclasses.fields(cls)}


def test_the_single_route_acts_on_every_option_a_forecast_runner_reads():
    """Options read by the tree or case-data runner, against the single one.

    Red on e-prep: ``dfi_opt`` is read by both other runners and not by
    the single-domain runner, and it is in neither table.
    """
    options = _option_names()
    others = (_read_names(TREE) | _read_names(CASE_DATA)) & options
    dropped = others - _read_names(SINGLE)
    unexplained = dropped - set(ACTED_ON_IN_SHARED_CODE) - NEST_ONLY
    assert not unexplained, (
        "the single-domain runner never reads these options, which another "
        "forecast runner acts on; make the single route act on each, refuse "
        "it by name, or name the shared module that acts on it: "
        f"{sorted(unexplained)}")
    for name, (module, _why) in ACTED_ON_IN_SHARED_CODE.items():
        assert _acts_on(ROOT / module, name), (name, module)
    # A table row that is no longer a difference is stale.
    stale = (set(ACTED_ON_IN_SHARED_CODE) | NEST_ONLY) - dropped
    assert not stale, sorted(stale)


def _experiment(tiles="off"):
    from woof import cyclone_setup as tc
    from woof.experiment import RelocationConfig

    _text, exp = tc.configuration_text(cycle=CYCLE, point=POINT, hours=6,
                                       tiles=tiles)
    exp = replace(exp, domains=exp.domains[:1], relocation=RelocationConfig())
    root = exp.domains[0]
    return replace(exp, domains=(replace(root, run=replace(
        root.run, dfi_opt=1, dfi_fwdstop_seconds=600)),))


def test_dfi_with_devices_is_refused_by_name_before_the_restore():
    from woof import prepared_single_domain_forecast as psdf

    exp = SimpleNamespace(root=SimpleNamespace(run=SimpleNamespace(dfi_opt=1)),
                          devices=SimpleNamespace(enabled=True), tiles=None,
                          domains=())
    with pytest.raises(ValueError, match=r"dfi_opt = 1 .*\[devices\]") as refused:
        psdf._dfi_resident_experiment(exp)
    assert "runs on one card" in str(refused.value)


def test_dfi_with_a_forced_store_road_is_refused_by_name():
    from woof import prepared_single_domain_forecast as psdf

    exp = SimpleNamespace(root=SimpleNamespace(run=SimpleNamespace(dfi_opt=3)),
                          devices=None, tiles=None, domains=())
    with pytest.raises(ValueError, match=r"--stream-init store.*dfi_opt = 3"):
        psdf._dfi_resident_experiment(exp, stream_init="store")


def test_dfi_sets_tiles_aside_and_says_so(capsys):
    from woof import prepared_single_domain_forecast as psdf
    from woof.core import streaming

    exp = _experiment(tiles="auto")
    assert exp.tiles.enabled
    resident = psdf._dfi_resident_experiment(exp)
    assert resident.tiles == streaming.OFF
    assert all(dc.tiles is None for dc in resident.domains)
    assert resident.root.run == exp.root.run
    assert "[tiles] is set aside for this run" in capsys.readouterr().out


def test_dfi_without_tiles_keeps_the_experiment(capsys):
    from woof import prepared_single_domain_forecast as psdf

    exp = _experiment(tiles="off")
    assert psdf._dfi_resident_experiment(exp) is exp
    assert capsys.readouterr().out == ""


def test_the_ensemble_member_loop_refuses_dfi_by_name():
    """The frozen single-domain loop has no filter: refused, naming who runs it."""
    from woof.dfi_control import refuse_unfiltered_route

    member = ROOT / "woof" / "ensemble" / "member.py"
    assert "refuse_unfiltered_route" in _calls(member, "run_member")
    exp = SimpleNamespace(domains=(SimpleNamespace(run=SimpleNamespace(dfi_opt=0)),))
    refuse_unfiltered_route(exp, "ensemble member (frozen single-domain loop)")
    exp = SimpleNamespace(domains=(SimpleNamespace(run=SimpleNamespace(dfi_opt=2)),))
    with pytest.raises(ValueError, match=r"dfi_opt = 2 .*not run by the ensemble "
                       r"member \(frozen single-domain loop\) route") as refused:
        refuse_unfiltered_route(exp, "ensemble member (frozen single-domain loop)")
    assert "woof go and woof run run it" in str(refused.value)


def test_the_filter_says_what_it_did_in_the_step_log(monkeypatch, capsys):
    """The phase the single route's progress.jsonl carries, and the line."""
    from woof.core import dfi_initialization as dfi
    from woof.progress_log import publish_step_log

    phases = []
    log = SimpleNamespace(phase=lambda name, seconds, **fields:
                          phases.append((name, fields)))
    clock = SimpleNamespace(ticks=225 * 4, tick_den=4)
    model = SimpleNamespace(root=SimpleNamespace(
        clock=clock, cfg=SimpleNamespace(run=SimpleNamespace(dfi_opt=1, dfi_nfilter=7))))
    publish_step_log(model, log)
    passes = ({"backward": False, "start": 0, "stop": 450, "steps": 60,
               "dt": 7.5, "timing": {}},)
    monkeypatch.setattr(dfi, "_initialize_tree", lambda *a, **k: passes)
    assert dfi.initialize_tree(model, start_time=None, output_directory=None) == passes
    (name, fields), = phases
    assert name == "dfi_initialization"
    assert fields["dfi_opt"] == 1 and fields["forecast_start_seconds"] == 225.0
    assert fields["passes"] == [{"backward": False, "start": 0, "stop": 450, "steps": 60}]
    out = capsys.readouterr().out
    assert "digital-filter initialization: dfi_opt = 1 (DFL)" in out
    assert "forward 0 s to 450 s" in out and "+225 s" in out


def test_the_filtered_input_reads_a_prepared_cache_reader(monkeypatch, tmp_path):
    """wrfinput_initialized_d01 from a prepared cache, as both prepared runners bind it.

    Red on e-prep: the bundle's PreparedCacheReader has ``read_array`` and
    ``arrays``; the filtered input asked it for ``array`` and ``_arrays``, so
    a digital-filter start from a prepared cache with
    ``dfi_write_filtered_input`` (the default) stopped after its passes.
    """
    import numpy as np
    from woof import wrf_direct
    from woof.core.dfi_output import DfiOutput

    class Seen(Exception):
        pass

    def fields(cache, static, geometry, valid, **_):
        assert cache.array("state/u") == "read state/u"
        assert "met/VEGFRA" in cache._arrays
        raise Seen

    monkeypatch.setattr(wrf_direct, "_load_static_geometry_receipt",
                        lambda *a: ({}, None))
    monkeypatch.setattr(wrf_direct, "_wrfinput_fields", fields)
    static = tmp_path / "static.npz"
    np.savez(static, x=np.zeros(1))
    reader = SimpleNamespace(read_array=lambda name: f"read {name}",
                             arrays={"met/VEGFRA": {}})
    bundle = SimpleNamespace(cache_reader=reader, static_path=static,
                             geometry_receipt_path=tmp_path / "g.json")
    out = object.__new__(DfiOutput)
    out.start_time = __import__("datetime").datetime(2026, 12, 8, 6)
    run = SimpleNamespace(mp_physics=28, sf_surface_physics=3,
                          num_soil_layers=9)
    import woof.config as config
    monkeypatch.setattr(config, "soil_layer_count", lambda cfg: 9)
    monkeypatch.setattr("dataclasses.asdict", lambda cfg: {})
    node = SimpleNamespace(cfg=SimpleNamespace(run=run, grid_id=1),
                           state=SimpleNamespace(p_top=5000.0))
    with pytest.raises(Seen):
        out._initialized_prepared(node, 225.0, {}, tmp_path / "wrfinput",
                                  SimpleNamespace(dfi_prepared_bundle=bundle))


class _Stream:
    """A stand-in stream that records whether a capture was opened."""

    def __init__(self):
        self.calls = []
        self.ptr = 1

    def synchronize(self):
        self.calls.append("sync")

    def begin_capture(self):
        self.calls.append("begin")

    def end_capture(self):
        self.calls.append("end")
        return "graph"

    def is_capturing(self):
        return "begin" in self.calls and "end" not in self.calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _run_pass(monkeypatch, capture):
    from woof.core import dfi_graph

    if capture:
        monkeypatch.setenv(dfi_graph.CAPTURE_ENV, "1")
    else:
        monkeypatch.delenv(dfi_graph.CAPTURE_ENV, raising=False)
    order = []
    monkeypatch.setattr("woof.core.dycore.step", lambda state, cfg: order.append(("step", state.elapsed_seconds)))
    monkeypatch.setattr("woof.core.dfi_runtime.load", lambda: None)
    monkeypatch.setattr("woof.core.health_ledger.HealthLedger",
                        lambda label: SimpleNamespace(drain=lambda: None))
    submitted = []
    monkeypatch.setattr("woof.core.dfi_runtime.submit_compiled_pass",
                        lambda *a, **k: submitted.append(a))
    interval = dfi_graph.PassInterval(0, 450, 225)
    state = SimpleNamespace(elapsed_seconds=0.0)
    cfg = SimpleNamespace(dt=225.0)
    stream = _Stream()
    pool = SimpleNamespace(malloc=None)
    # The pass asks the array library only for its allocator scope; a
    # stand-in keeps this a processor test (no device, no array library).
    import contextlib
    import sys
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        using_allocator=lambda malloc: contextlib.nullcontext())))
    compiled = dfi_graph.capture_model_pass(
        state, cfg, interval, stream=stream, pool=pool,
        before_step=lambda i: order.append(("before", i)),
        after_step=lambda i: order.append(("after", i)),
        at_end=lambda: order.append(("end",)))
    compiled.submit()
    return order, stream.calls, compiled, submitted


@pytest.mark.parametrize("capture", [False, True])
def test_a_filter_pass_runs_its_hooks_in_order_captured_or_not(monkeypatch, capture):
    """The default runs each pass as it goes; WOOF_DFI_CAPTURE=1 captures it.

    Red on e-prep: every pass was captured, and a suite whose schemes do not
    capture (legacy RRTMG, the radiation's solar geometry, RUC's fused land
    surface: the HRRR and RRFS suites) stopped before its first step.
    """
    order, calls, compiled, submitted = _run_pass(monkeypatch, capture)
    assert order == [("before", 0), ("step", 0.0), ("after", 0),
                     ("before", 1), ("step", 225.0), ("after", 1), ("end",)]
    assert ("begin" in calls) is capture
    assert compiled.executed is (not capture)
    assert len(submitted) == (1 if capture else 0)
    with pytest.raises(RuntimeError, match="only once"):
        compiled.submit()


def test_a_filter_launch_lays_its_history_from_the_filtered_start():
    """DFL: frames from the window midpoint, as the clock writes them.

    Red on e-prep: a finished rrfs-ens-hi 3 km DFL run (fwdstop 450 s, five-
    minute history) was failed, "history handoff published 36 frames,
    expected 37".
    """
    from datetime import datetime
    from woof import prepared_single_domain_forecast as psdf

    exp = SimpleNamespace(start_time=datetime(2026, 12, 8, 6), run_seconds=10800.0,
                          dt_exact=lambda grid_id: Fraction(12),
                          root=SimpleNamespace(grid_id=1, run=SimpleNamespace(
                              history_interval2_s=0.0, history_interval_change_s=0.0)))
    plain = psdf._root_output_schedule(
        exp, 300.0, clock=SimpleNamespace(dfi_start_ticks=0, tick_den=2),
        restored_seconds=None, begin_seconds=0.0, end_seconds=None)
    assert len(plain) == 37 and plain[0][2] == "wrfout_d01_2026-12-08_06_00_00"
    assert plain == psdf._history_output_schedule(
        start_time=exp.start_time, run_seconds=exp.run_seconds, cadence_seconds=300.0)
    dfl = psdf._root_output_schedule(
        exp, 300.0, clock=SimpleNamespace(dfi_start_ticks=450, tick_den=2),
        restored_seconds=None, begin_seconds=0.0, end_seconds=None)
    assert len(dfl) == 36
    assert dfl[0][:1] == (225.0,) and dfl[0][2] == "wrfout_d01_2026-12-08_06_03_45"
    assert dfl[-1][0] == 225.0 + 35 * 300.0 and dfl[-1][2] == "wrfout_d01_2026-12-08_08_58_45"
    resumed = psdf._root_output_schedule(
        exp, 300.0, clock=SimpleNamespace(dfi_start_ticks=450, tick_den=2),
        restored_seconds=3825.0, begin_seconds=0.0, end_seconds=None)
    assert resumed[0][0] == 4125.0


def test_the_radiation_calendar_reads_a_time_before_the_start():
    """TDFI and DDFI call radiation before the analysis.

    Red on e-prep: "elapsed_seconds must be finite and non-negative", and
    every TDFI and DDFI start with radiation stopped before its first pass
    (rrfs-ens-hi 3 km, dfi_bckstop_seconds = -1200 and -600).
    """
    from datetime import datetime
    import numpy as np
    from woof.core.wrf_radiation_clock import wrf_calendar_scalars

    start = datetime(2026, 12, 8, 6)
    julian, xtime, gmt = wrf_calendar_scalars(start, -600.0)
    assert xtime == np.float32(-10.0) and gmt == np.float32(6.0)
    later_julian, _, _ = wrf_calendar_scalars(datetime(2026, 12, 8, 5, 50), 0.0)
    assert julian == later_julian
    assert wrf_calendar_scalars(start, -90061.5)[1] == np.float32(-1501.025)
    assert wrf_calendar_scalars(start, 600.0)[1] == np.float32(10.0)
    with pytest.raises(ValueError, match="finite"):
        wrf_calendar_scalars(start, float("nan"))


@pytest.mark.parametrize("rdlai2d", [True, False])
def test_a_filter_phase_keeps_the_seeded_leaf_area(monkeypatch, rdlai2d):
    """phy_init at a DFI phase keeps RUC's seeded LAI under rdlai2d.

    Red on e-prep: the fresh driver's LAI started not-a-number and RUC
    refused the first DFI step of a real HRRR 3 km start (Ohio 292 x 230,
    rdlai2d = true): "this road seeded no LAI field before the first
    land-surface step".
    """
    import numpy as np
    from woof.core import dfi_model

    seeded = np.full((2, 3), 1.7, dtype=np.float32)
    old = SimpleNamespace(fields={"lai": seeded.copy(), "tsk": np.ones((2, 3))})
    state = SimpleNamespace(physics=old, **{name: np.zeros(1) for name in
                            ("phb", "pb", "alb", "mub2d", "thb", "dphb_resid")})
    factory = dfi_model.DfiPhysicsInitialization(state, {"cumulus": None})
    fresh = SimpleNamespace(fields={"lai": np.full((2, 3), np.nan, dtype=np.float32)})
    monkeypatch.setattr("woof.core.physics.initialize_physics", lambda state, cfg, **kw: fresh)
    monkeypatch.setattr("woof.core.dycore.update_diagnostics", lambda state, opt: None)
    cfg = SimpleNamespace(rdlai2d=rdlai2d, hypsometric_opt=2)
    driver = factory.reinitialize(cfg, epoch=0)
    assert driver is fresh
    if rdlai2d:
        np.testing.assert_array_equal(driver.fields["lai"], seeded)
    else:
        assert np.isnan(driver.fields["lai"]).all()


def test_radiation_counts_its_steps_from_the_filter_phase():
    """ITIMESTEP restarts at each DFI phase and at the forecast after it.

    Red on e-prep: a TDFI or DDFI forward pass begins before the analysis,
    and radiation, counting from the analysis, was refused with "MYNN
    radiation itimestep must be a positive int" (rrfs-ens-hi 3 km, MYNN,
    legacy RRTMG).  Every radiation site counts from the phase, as the
    physics driver does.
    """
    import re
    from woof.core.mynn_radiation import phase_elapsed, wrf_itimestep

    state = SimpleNamespace(elapsed_seconds=-600.0, _dfi_physics_epoch=-600.0)
    assert wrf_itimestep(phase_elapsed(state), 7.5) == 1
    state.elapsed_seconds = -592.5
    assert wrf_itimestep(phase_elapsed(state), 7.5) == 2
    plain = SimpleNamespace(elapsed_seconds=75.0)
    assert phase_elapsed(plain) == 75.0
    stale = []
    for path in sorted((ROOT / "woof" / "core").glob("*.py")):
        if re.search(r"wrf_itimestep\(\s*state\.elapsed_seconds", path.read_text(encoding="utf-8")):
            stale.append(path.name)
    assert not stale, stale


def test_full_history_frames_follow_a_filter_launch():
    """Full frames sit on the lattice the history alarms follow after DFL.

    Red on e-prep: a real HRRR 3 km DFL start (Ohio, frames 14:05, 14:35,
    ..., [output] full_history_interval_s = 1800) wrote every frame with the
    between-hours subset, because the lead was counted from START_DATE.
    """
    from datetime import datetime
    from woof.io import wrfout

    writer = object.__new__(wrfout.AsyncDomainWrfoutWriter)
    writer.global_attrs = {"START_DATE": "2025-12-10_14:00:00"}
    assert writer._frame_lead_seconds(datetime(2025, 12, 10, 14, 35)) == 2100.0
    writer.lead_origin_seconds = 300.0
    assert writer._frame_lead_seconds(datetime(2025, 12, 10, 14, 35)) == 1800.0
    spec = SimpleNamespace(start_ticks=0, history_begin_ticks=0)
    node = SimpleNamespace(cfg=SimpleNamespace(full_history_interval_s=1800.0,
                                               quicklook_output="quick"),
                           clock=SimpleNamespace(spec=spec, tick_den=1, dfi_start_ticks=300))
    assert wrfout.quicklook_selection(node, 2100) is None
    assert wrfout.quicklook_selection(node, 1800) == "quick"
    node.clock.dfi_start_ticks = 0
    assert wrfout.quicklook_selection(node, 1800) is None


def test_a_filter_pass_that_blows_up_is_named(monkeypatch):
    """A non-finite pass is named as the filter's, not as a later scheme's.

    Red on e-prep: a TDFI backward pass that grew to not-a-number on a real
    3 km start stopped the run later, in RUC, with "hfx must be finite".
    """
    import numpy as np
    from woof.core import dfi_initialization as dfi

    fake = SimpleNamespace(isfinite=np.isfinite)
    monkeypatch.setitem(__import__("sys").modules, "cupy", fake)
    phase = SimpleNamespace(backward=True, start=0, stop=-1200)
    good = SimpleNamespace(**{name: np.zeros(3) for name in dfi._PASS_FIELDS})
    dfi._require_finite_pass(good, phase, 3)
    bad = SimpleNamespace(**{name: np.zeros(3) for name in dfi._PASS_FIELDS})
    bad.thp = np.array([0.0, np.nan, 1.0])
    with pytest.raises(FloatingPointError, match=r"backward pass \(0 s to -1200 s, dfi_opt = 3\).*\(thp\).*dfi_opt = 1 \(DFL\)"):
        dfi._require_finite_pass(bad, phase, 3)

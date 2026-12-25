"""Lossless offline forcing, including restarts that revisit the first interval."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta
import hashlib
import os

import numpy as np
import pytest

from woof import offline_child as oc
from woof import parent_strip as ps
from test_offline_child import _history, _mp28_child_config, _physics_binding
from _strip_stop_writer import stop_writer, write_history


def _archive(tmp_path):
    start = datetime(2023, 3, 31, 21)
    paths = [tmp_path / f"parent-{i}.nc" for i in range(5)]
    cfg = replace(_mp28_child_config(mp=8), nx=36, ny=30, run_seconds=1200.)
    placement = oc.OfflineChildPlacement(28, 26, 36, 30, 3, 6, 5)
    writer = ps._Writer(tmp_path, cfg, placement, 5, start, 0, 60)
    for i, path in enumerate(paths):
        _history(path, start + timedelta(seconds=i * 300),
                 ny=26, nx=28, signal=float(i), qnrain=1e6 + 100 * i)
        with oc._ParentHistory(path) as data:
            fields = {n: oc._read_record(data, n) for n, *_ in writer.layout}
        writer.capture(fields, i * 60)
    writer.close(True)
    contract = oc.validate_parent_history(
        paths, max_boundary_interval_seconds=300.,
        physics_binding=_physics_binding(tmp_path))
    return cfg, placement, contract


def test_strip_matches_every_frame_and_exact_restart_hash(tmp_path):
    from woof.state_serialization_contract import _lateral_fingerprint_interval

    cfg, placement, contract = _archive(tmp_path)
    strip = ps.select_strip("auto", contract, placement, cfg)
    assert strip.interval == 300 and strip.count == 4
    opts = dict(child_cfg=ps.use_strip(strip, cfg, announce=False), backend="cpu",
                geography=None)
    frames = oc.build_offline_lateral_boundaries(contract, placement, **opts)
    prepared, report = ps.strip_boundaries(strip, contract, placement, **opts)
    lazy = prepared.boundaries.intervals
    expected = hashlib.sha256()
    lazy.start_prefetch()
    try:
        for i, actual in enumerate(lazy):
            assert actual.ring_prepared
            full = frames.boundaries.intervals[i]
            _lateral_fingerprint_interval(expected, full)
            assert actual.end_frame_sha256 == full.end_frame_sha256
            assert actual.fields.keys() == full.fields.keys()
            for name in actual.fields:
                for side in ("west", "south", "east", "north"):
                    a, b = (getattr(iv.fields[name], side) for iv in (actual, full))
                    assert a.value.tobytes() == b.value.tobytes()
                    assert a.tendency.tobytes() == b.tendency.tobytes()
        assert len(lazy.cache) == 2
        assert lazy.setup_digest(hashlib.sha256()) == expected.hexdigest()
        assert lazy.setup_digest(hashlib.sha256()) == expected.hexdigest()
        assert lazy.setup_digest(hashlib.sha256(b"changed")) != expected.hexdigest()
        assert report["served_fraction_of_source_by_side"]["nr"]["west"] == 1.
        assert report["served_fraction_of_source_by_side"]["qr"]["east"] is None
    finally:
        lazy.close()


def test_lazy_strip_does_not_retain_the_initial_device_snapshot(tmp_path, monkeypatch):
    import gc
    import weakref
    from woof.ingest import lateral_bc as lbc

    class Snapshot:
        def scratch(self, shape, slot):
            return np.empty(shape, np.float32)

    cfg, placement, contract = _archive(tmp_path)
    strip = ps.select_strip("auto", contract, placement, cfg)
    prepared, _ = ps.strip_boundaries(
        strip, contract, placement, child_cfg=ps.use_strip(strip, cfg, announce=False),
        backend="cpu", geography=None)
    monkeypatch.setattr(lbc, "_reload_streaming_external_interval", lambda *args: None)
    monkeypatch.setattr(lbc, "_allocate_evaluated_interval", lambda *args: None)
    state = Snapshot()
    ref = weakref.ref(state)
    lbc.attach_streaming_lateral_boundaries(state, prepared.boundaries)
    del state
    gc.collect()
    assert ref() is None
    series = prepared.boundaries.intervals
    later = series[1]
    with pytest.raises(ValueError, match="identical inventories"):
        series.validate(replace(later, fields={**later.fields, "extra": later.fields["u"]}))


def test_strip_switches_to_host_store_after_initial_snapshot(tmp_path):
    from types import SimpleNamespace
    from woof.core.streamed_state import CanonicalStoreState

    cfg, placement, contract = _archive(tmp_path)
    expected = ps.select_strip("auto", contract, placement, cfg).path.read_bytes()
    output = object.__new__(ps.StripOutput)
    writer = ps._Writer(tmp_path / "streamed", cfg, placement, 5, contract.start_time, 0, 60)
    output.writers = {placement: writer}
    state = CanonicalStoreState(SimpleNamespace(), cfg, store={}, geography={},
                                scalars={}, inventory={}, geography_inventory={})
    for i, frame in enumerate(contract.frames):
        with oc._ParentHistory(frame.path) as data:
            fields = {n: oc._read_record(data, n) for n, *_ in writer.layout}
        if i == 0:
            writer.capture(fields, 0)
            # A device index cannot be used to gather from host memory.
            writer.device_indices = None
        else:
            output.capture(i * 60, state, SimpleNamespace(history_fields=lambda: fields))
    output.close()
    assert writer.path.read_bytes() == expected


def test_cuda_prefetch_reuses_one_stream_for_nonsequential_reads(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys

    streams = []

    def make_stream(*, non_blocking):
        assert non_blocking
        streams.append(nullcontext())
        return streams[-1]

    def device(index=None):
        if index is None:
            return SimpleNamespace(id=2)
        assert index == 2
        return nullcontext()

    cuda = SimpleNamespace(Device=device, Stream=make_stream)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    donors = SimpleNamespace(options={"backend": "cuda"},
                             strip=SimpleNamespace(interval=60, count=10))
    tables = ps._Intervals(donors, {})
    monkeypatch.setattr(tables, "_build", lambda i: i)
    tables.start_prefetch()
    try:
        assert [tables[i] for i in (1, 2, 6, 5)] == [1, 2, 6, 5]
    finally:
        tables.close()
    assert len(streams) == 1


@pytest.mark.parametrize("flag", [None, 2.])
def test_strip_overrides_both_frame_controls(tmp_path, capsys, flag):
    cfg, placement, contract = _archive(tmp_path)
    config = tmp_path / "child.toml"
    config.write_text("[run]\nlbc_hydrometeor_envelope_km = 25.0\n")
    held = oc.child_edge_config(replace(cfg, lbc_hydrometeor_envelope_km=25.),
                                config, 900., edge_hold=flag)
    strip = ps.select_strip("auto", contract, placement, held)
    selected, edge, summary = ps.plan_boundary_source(
        strip, held, 900., "steering", announce=True)
    assert selected.lbc_hydrometeor_envelope_km == edge.envelope_km == 0
    assert edge.seconds == summary["interval_seconds"] == float(strip.interval)
    assert edge.policy == summary["policy"] == summary["child_transport"] == "linear"
    assert capsys.readouterr().err.count("Child edge") == 1
    off = ps.select_strip("off", contract, placement, held)
    with pytest.raises(oc.OfflineChildContractError, match="requires --edge-hold 0"):
        ps.plan_boundary_source(off, held, 900., "steering", announce=False)
    _, edge, summary = ps.plan_boundary_source(off, selected, 900., "steering", announce=False)
    assert edge.policy == summary["child_transport"] == "steering"
    assert edge.seconds < 900.


def test_auto_transport_only_reconstructs_frame_fallback(tmp_path):
    cfg, placement, contract = _archive(tmp_path)
    strip = ps.select_strip("auto", contract, placement, cfg)
    selected, edge, summary = ps.plan_boundary_source(
        strip, cfg, 900., "auto", announce=False)
    assert edge.policy == summary["child_transport"] == "linear"
    assert edge.seconds == float(strip.interval)
    _, edge, summary = ps.plan_boundary_source(
        None, selected, 900., "auto", source_mp=contract.source_mp_physics, announce=False)
    assert edge.policy == summary["child_transport"] == "auto" and edge.seconds <= 60.


def test_auto_only_matches_declared_box_and_rejects_corruption(tmp_path):
    cfg, placement, contract = _archive(tmp_path)
    strip = ps.select_strip("auto", contract, placement, cfg)
    other = replace(placement, i_parent_start=7)
    assert ps.select_strip("auto", contract, other, cfg) is None
    assert ps.select_strip("off", contract, placement, cfg) is None
    with pytest.raises(oc.OfflineChildContractError, match="placement"):
        ps.select_strip(strip.path, contract, other, cfg)
    with pytest.raises(oc.OfflineChildContractError, match="width"):
        ps.select_strip("auto", contract, placement, replace(cfg, spec_bdy_width=6))
    with pytest.raises(oc.OfflineChildContractError, match="cover"):
        ps.select_strip("auto", contract, placement, replace(cfg, run_seconds=1500))
    with strip.path.open("r+b") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="corrupt parent strip record"):
        strip.record(0, 0)
    with strip.path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"!")
    with pytest.raises(oc.OfflineChildContractError, match="index"):
        ps.select_strip("auto", contract, placement, cfg)


def test_strip_clock_and_sibling_requests(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    ps.add_strip_arguments(parser)
    monkeypatch.delenv(ps._ENV, raising=False)
    cfg = replace(_mp28_child_config(mp=8), nx=112, ny=112, dt=4., run_seconds=14400.)
    args = parser.parse_args(["--child-strip", "25,25,240,240,3",
                              "--child-strip", "12,13,120,90,3,8",
                              "--strip-steps", "15", "--strip-start-seconds", "7200"])
    with ps.strip_scope(args):
        output = ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31, 19), None)
        assert len(output.writers) == 2
        for p, writer in output.writers.items():
            assert writer.due(1800) and writer.due(1815)
            assert not writer.due(1785) and not writer.due(1801)
            assert writer.header["width"] == (7 if p.child_nx == 240 else 8)
            assert 0 < len(writer.coords[""]) < p.parent_nx * p.parent_ny // 3
    assert ps._ENV not in os.environ
    with ps.strip_scope(parser.parse_args([])):
        assert ps.strip_output(tmp_path, cfg, None, None) is None


def test_strip_namelist_starts_width_and_help(tmp_path):
    from woof.downscale import register_cli

    path = tmp_path / "namelist.input"
    path.write_text("""&time_control
 start_year = 2023, 2023,
 start_month = 3, 3,
 start_day = 31, 31,
 start_hour = 19, 21,
 start_minute = 0, 0,
 start_second = 0, 0,
/
&domains
 parent_id = 1, 1,
 e_we = 113, 241,
 e_sn = 113, 241,
 i_parent_start = 1, 25,
 j_parent_start = 1, 25,
 parent_grid_ratio = 1, 3,
/
""")
    assert list(ps._namelist_boxes(path)) == [([25, 25, 240, 240, 3], 7200)]
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    register_cli(sub)
    assert "perimeter strip written by the parent" in sub.choices["downscale"].format_help()
    assert "--until-strip-end" in sub.choices["downscale"].format_help()
    assert "edge hold follows the parent frame interval" in sub.choices["downscale"].format_help()
    cfg = replace(_mp28_child_config(mp=8), nx=112, ny=112, dt=4., run_seconds=7264.)
    args = argparse.Namespace(child_strip=[str(path)])
    with ps.strip_scope(args):
        output = ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31, 19), None)
        writer, = output.writers.values()
        assert writer.first == 1800 and writer.due(1816)
    args.child_strip = ["namelist"]
    args.met_em = tmp_path
    with ps.strip_scope(args):
        writer, = ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31, 19), None).writers.values()
        assert writer.first == 1800


def test_point_and_interrupted_write(tmp_path, monkeypatch):
    monkeypatch.delenv(ps._ENV, raising=False)
    parser = argparse.ArgumentParser()
    ps.add_strip_arguments(parser)
    args = parser.parse_args(["--strip-point", "42,-92,240,240,3", "--strip-steps", "1"])
    cfg = replace(_mp28_child_config(mp=8), nx=112, ny=112, dt=4.)
    j, i = np.indices((112, 112))
    latlon = lambda: (42 + (j - 63) * .01, 268 + (i - 63) * .01)
    with pytest.raises(RuntimeError, match="stop"):
        with ps.strip_scope(args):
            output = ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31, 19), latlon)
            placement, = output.writers
            assert (placement.i_parent_start, placement.j_parent_start) == (25, 25)
            writer = output.writers[placement]
            fields = {
                name: np.ones((nz, 112 + (stagger == "y"), 112 + (stagger == "x")), "f4")
                for name, stagger, nz, span in writer.layout
            }
            writer.capture(fields, 0)
            raise RuntimeError("stop")
    assert writer.stream.closed and len(ps._header(writer.path)["index"]) == 1
    assert ps._ENV not in os.environ


def test_wrong_donor_refused_even_when_geometry_and_clock_match(tmp_path):
    cfg, placement, contract = _archive(tmp_path)
    strip = ps.select_strip("auto", contract, placement, cfg)
    shifted = replace(strip, first=1, count=3)
    with pytest.raises(oc.OfflineChildContractError, match="initial history"):
        ps.strip_boundaries(shifted, contract, placement, child_cfg=cfg,
                            backend="cpu", geography=None)


def test_fixed_metem_parent_discovers_only_active_children(tmp_path, monkeypatch):
    monkeypatch.delenv(ps._ENV, raising=False)
    parser = argparse.ArgumentParser()
    ps.add_strip_arguments(parser)
    parser.set_defaults(command="run", met_em=tmp_path)
    path = tmp_path / "namelist.input"
    text = """&time_control
 start_year = 2023, 2023,
 start_month = 3, 3,
 start_day = 31, 31,
 start_hour = 19, 21,
/
&domains
 max_dom = 2,
 parent_id = 0, 1, 1,
 e_we = 113, 241, 241,
 e_sn = 113, 241, 241,
 i_parent_start = 1, 25, 12,
 j_parent_start = 1, 25, 12,
 parent_grid_ratio = 1, 3, 3,
/
"""
    cfg = replace(_mp28_child_config(mp=18), nx=112, ny=112, dt=4., run_seconds=14400.)
    start = datetime(2023, 3, 31, 19)
    path.write_text(text)
    with ps.strip_scope(parser.parse_args([])):
        output = ps.strip_output(tmp_path, cfg, start, None)
        writer, = output.writers.values()
        assert writer.first == 1800 and writer.stride == 15
        assert writer.due(1815)
        short = replace(cfg, run_seconds=7200.)
        assert ps.strip_output(tmp_path, short, start, None) is None
    resume = parser.parse_args([])
    resume.restart = "continued.npz"
    with ps.strip_scope(resume):
        resumed = ps.strip_output(tmp_path, cfg, start, None, resume_step=1500)
        assert len(resumed.writers) == 1
    with ps.strip_scope(parser.parse_args(["--child-strip", "off"])):
        assert ps.strip_output(tmp_path, cfg, start, None) is None
    with ps.strip_scope(parser.parse_args(["--child-strip", "11,12,120,120,3"])):
        placement, = ps.strip_output(tmp_path, cfg, start, None).writers
        assert placement.i_parent_start == 11
    with pytest.raises(ValueError, match="off"):
        with ps.strip_scope(parser.parse_args(["--child-strip", "off", "--strip-steps", "1"])):
            pass
    path.write_text(text.replace("max_dom = 2", "max_dom = 1"))
    with ps.strip_scope(parser.parse_args([])):
        assert ps.strip_output(tmp_path, cfg, start, None) is None
    # A variable clock writes the same boxes.
    path.write_text(text.replace("max_dom = 2,", "max_dom = 2, use_adaptive_time_step = .true.,"))
    with ps.strip_scope(parser.parse_args([])):
        output = ps.strip_output(tmp_path, cfg, start, None, variable=True)
        writer, = output.writers.values()
        assert writer.first == 7200 and writer.stride == 60
    assert ps._ENV not in os.environ


@pytest.mark.parametrize("dt,span,child_dt,stride", [
    (4.8, 7200, None, 12),           # 57.6 s, 36 ratio-three steps
    (4.8, 7200, "4/3", 10),          # 48 s, 36 independent steps
    (100 / 21, 5200, None, 12),     # 1092 steps, divisible by 13 too
    (100 / 21, 5200, "1", 0),       # first integer multiple is 100 s
])
def test_fractional_strip_cadence(tmp_path, capsys, dt, span, child_dt, stride):
    from fractions import Fraction

    parser = argparse.ArgumentParser()
    ps.add_strip_arguments(parser)
    argv = ["--child-strip", "25,25,240,240,3", "--strip-start-seconds", "2400"]
    if child_dt:
        argv.extend(["--strip-child-dt", child_dt])
    cfg = replace(_mp28_child_config(mp=8), nx=112, ny=112, dt=dt,
                  run_seconds=2400 + span)
    with ps.strip_scope(parser.parse_args(argv)):
        if not stride:
            with pytest.raises(ValueError, match="whole child steps"):
                ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31), None)
            return
        out = ps.strip_output(tmp_path, cfg, datetime(2023, 3, 31), None)
        writer, = out.writers.values()
        interval = Fraction(writer.header["interval"])
        parent_step = Fraction(dt).limit_denominator()
        assert writer.stride == stride
        assert interval == stride * parent_step <= 60
        assert interval % (Fraction(child_dt) if child_dt else parent_step / 3) == 0
        assert writer.due(int(cfg.run_seconds / parent_step))
        assert f"every {stride} parent steps" in capsys.readouterr().out


def test_point_child_clock_lands_on_fractional_strip(tmp_path):
    from woof.downscale import child_clock_step
    from fractions import Fraction

    _, placement, contract = _archive(tmp_path)
    path = tmp_path / "fractional.gstrip"
    writer = ps._Writer(tmp_path, replace(_mp28_child_config(mp=8), dt=4.8),
                        placement, 5, contract.start_time, 0, 12)
    writer.path = path
    for step in (0, 12):
        writer.capture({name: np.zeros((nz, 26 + (s == "y"), 28 + (s == "x")), "f4")
                        for name, s, nz, span in writer.layout}, step)
    writer.close(True)
    clocks = ps.point_boundary_clocks(path, 60., 300.)
    assert clocks == (60., 57.6)
    dt = child_clock_step(4.8 / 3, (*clocks, 7200, 600, 300))
    assert Fraction(288, 5) % Fraction(dt).limit_denominator() == 0
    assert ps.point_boundary_clocks(None, 60., 300.) == (60., 300.)


@pytest.mark.parametrize("numerator,denominator,delay,duration", [
    (24, 5, 144, 720),
    (100, 21, 2400, 7600),
])
def test_tree_uses_exact_clock_for_delayed_strip(tmp_path, numerator, denominator,
                                                 delay, duration):
    from fractions import Fraction
    from types import SimpleNamespace

    step = Fraction(numerator, denominator)
    cfg = replace(_mp28_child_config(mp=8), nx=112, ny=112,
                  dt=float(np.float32(step)), run_seconds=duration)
    root = SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=1),
                           grid=SimpleNamespace(latlon_mass=None))
    clock = SimpleNamespace(dt_exact=lambda grid_id: step, start_time=datetime(2023, 3, 31))
    model = SimpleNamespace(root=root, schedule=SimpleNamespace(clock=clock))
    args = argparse.Namespace(child_strip=["25,25,240,240,3"], strip_start_seconds=delay)
    with ps.strip_scope(args):
        output = ps.tree_strips(model, tmp_path, None)
        writer, = output.writers.values()
        assert writer.first == delay / step
        assert writer.stride == 12
        assert Fraction(writer.header["interval"]) == 12 * step
        assert writer.due(duration / step)
        assert root.cfg.run.dt != float(step)


class _Clock:
    """The root clock of a variable-step run, in hundredths of a second."""

    tick_den = 100

    def __init__(self, ticks=0):
        self.ticks, self.step_ticks = ticks, 0


def _variable_run(output, box, frames, steps, *, clock, stop=None):
    """Drive the writer as the run loop does, over a state linear in time."""
    def state(ticks):
        t = np.float32(ticks / 100 / 300)
        low, high = frames
        return {n: low[n] * (1 - t) + high[n] * t for n in low}

    output._fields = lambda ticks, stepper: state(ticks)
    output.end_step(clock, clock.ticks, None)
    for step in steps:
        if stop is not None and clock.ticks >= stop:
            break
        clock.step_ticks = step
        output.begin_step(clock, clock.ticks, None)
        clock.ticks += step
        output.end_step(clock, clock.ticks, None)


#: 300 s in steps that land on no whole minute between the ends.
_STEPS = (1733, 1820, 1911, 2006, 2106, 1777, 1865, 1958, 2055, 2157, 2264, 2377, 2495, 3476)


def test_a_variable_clock_writes_even_records_between_its_steps(tmp_path, monkeypatch):
    """The default clock's own runs could not write the edge file at all."""
    from fractions import Fraction
    from types import SimpleNamespace

    assert sum(_STEPS) == 30000
    monkeypatch.delenv(ps._ENV, raising=False)
    start = datetime(2023, 3, 31, 21)
    cfg = replace(_mp28_child_config(mp=8), nx=28, ny=26, dt=20., run_seconds=300.,
                  output_interval_s=300.)
    paths = [tmp_path / f"parent-{i}.nc" for i in range(2)]
    frames = []
    root = SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=1), clock=_Clock(),
                           grid=SimpleNamespace(latlon_mass=None))
    model = SimpleNamespace(root=root, schedule=SimpleNamespace(clock=SimpleNamespace(
        dt_exact=lambda grid_id: Fraction(20), start_time=start)))
    with ps.strip_scope(argparse.Namespace(child_strip=["6,5,36,30,3,5"])):
        output = ps.tree_strips(model, tmp_path, object())
        writer, = output.writers.values()
        assert writer.header["interval"] == "60" and writer.stride == 60
        for i, path in enumerate(paths):
            _history(path, start + timedelta(seconds=300 * i), ny=26, nx=28,
                     signal=float(i), qnrain=1e6 + 100 * i)
            with oc._ParentHistory(path) as data:
                frames.append({n: oc._read_record(data, n) for n, *_ in writer.layout})
        _variable_run(output, None, frames, _STEPS, clock=root.clock)
        output.close()
        assert [row[0] for row in writer.index] == [0, 60, 120, 180, 240, 300]
        path = writer.path
        archive = ps._header(path)
        strip = ps.ParentStrip(path, archive, 0, 5, Fraction(60))
        for i in range(6):
            got = strip.record(i, writer.layout[-1][-1].stop)
            t = i / 5
            for name, stagger, levels, span in writer.layout:
                at = writer.coords[stagger]
                low, high = (f[name].reshape(levels, -1)[:, at] for f in frames)
                want = low * (1 - t) + high * t
                values = got[span].reshape(levels, -1)
                if i in (0, 5):
                    np.testing.assert_array_equal(values, want)
                else:
                    np.testing.assert_allclose(values, want, rtol=3e-6, atol=2e-4)
    # The child takes a step of its own spacing, whole in the interval.
    assert ps.point_child_step(path, None, 3) is None
    assert ps.point_boundary_clocks(path, 60., 300.) == (60., 60.)
    contract = oc.validate_parent_history(
        paths, max_boundary_interval_seconds=300., physics_binding=_physics_binding(tmp_path))
    placement = oc.OfflineChildPlacement(28, 26, 36, 30, 3, 6, 5)
    child = replace(cfg, nx=36, ny=30, dt=4., run_seconds=300.)
    chosen = ps.select_strip(str(path), contract, placement, child)
    assert (chosen.first, chosen.count, chosen.interval) == (0, 5, 60)
    ps.strip_boundaries(chosen, contract, placement, child_cfg=child, geography=None,
                        backend="cpu")


def test_a_variable_clock_resumes_its_edge_file_byte_for_byte(tmp_path, monkeypatch):
    from fractions import Fraction

    monkeypatch.delenv(ps._ENV, raising=False)
    start = datetime(2023, 3, 31, 21)
    cfg = replace(_mp28_child_config(mp=8), nx=28, ny=26, dt=20., run_seconds=300.,
                  output_interval_s=300.)
    frames = []
    for i in range(2):
        path = tmp_path / f"parent-{i}.nc"
        _history(path, start, ny=26, nx=28, signal=float(i), qnrain=1e6 + 100 * i)
        with oc._ParentHistory(path) as data:
            frames.append({n: oc._read_record(data, n) for n, *_ in ps._layout(
                ps._inventory(8, cfg.use_theta_m), {s: [0] for s in ("", "x", "y")}, cfg.nz)})
    written = []
    with ps.strip_scope(argparse.Namespace(child_strip=["6,5,36,30,3,5"])):
        for name, stop in (("whole", None), ("cut", 13218)):
            folder = tmp_path / name
            clock = _Clock()
            output = ps.strip_output(folder, cfg, start, None, variable=True)
            _variable_run(output, None, frames, _STEPS, clock=clock, stop=stop)
            if stop is not None:
                assert clock.ticks == stop
                kept = output.checkpoint()
                # The run goes on past its checkpoint before it dies.
                _variable_run(output, None, frames, _STEPS[7:9], clock=clock)
                output.close(False)
                output = ps.strip_output(folder, cfg, start, None, variable=True,
                                         resume_seconds=Fraction(stop, 100))
                assert output.checkpoint() == kept
                _variable_run(output, None, frames, _STEPS[7:], clock=_Clock(stop))
            output.close()
            written.append(next(iter(output.writers.values())).path.read_bytes())
    assert written[0] == written[1]


def test_run_help_names_the_child_step_flag():
    """Another tool detects the build with the fixed strip cadence by this flag."""
    from woof.cli import build_parser

    parser = build_parser()
    sub = next(action for action in parser._actions
               if isinstance(action, argparse._SubParsersAction))
    assert "--strip-child-dt" in sub.choices["run"].format_help()


_write_history = write_history


def test_live_strip_survives_exit_and_resumes_byte_exactly(tmp_path, capsys):
    import multiprocessing

    cfg, placement, contract = _archive(tmp_path)
    expected = ps.select_strip("auto", contract, placement, cfg)
    directory = tmp_path / "stopped"
    proc = multiprocessing.get_context("spawn").Process(
        target=stop_writer, args=(directory, cfg, placement,
                                   [f.path for f in contract.frames], contract.physics_binding))
    proc.start()
    proc.join(30)
    if proc.is_alive():
        proc.kill()
        proc.join()
    assert proc.exitcode == 17
    path = directory / expected.path.name
    assert path.is_file()
    with path.open("ab") as stream:
        # Partial fourth record after a complete record header.
        stream.write(ps._RECORD.pack(180, 200, bytes(32)) + b"partial")
    assert len(ps._header(path)["index"]) == 3
    with pytest.raises(oc.OfflineChildContractError, match="21:10:00Z.*--until-strip-end"):
        ps.select_strip(path, contract, placement, cfg)
    strip = ps.select_strip(path, contract, placement, cfg, until_end=True)
    limited = ps.use_strip(strip, cfg, announce=True)
    assert "21:10:00Z" in capsys.readouterr().err
    assert strip.count == 2 and limited.run_seconds == 600
    resumed = ps._Writer(directory, cfg, placement, 5, contract.start_time, 0, 60,
                         resume_step=125)
    assert resumed.next_step == 180
    _write_history(resumed, contract, [3, 4])
    resumed.close(True)
    assert path.read_bytes() == expected.path.read_bytes()
    strip.verify_records()
    # A child admitted before sealing keeps reading its original records.
    size = resumed.layout[-1][-1].stop
    np.testing.assert_array_equal(strip.record(2, size), expected.record(2, size))
    assert strip.count == 2


@pytest.mark.parametrize("mismatch,reason", [
    ("placement", "child box"), ("stride", "cadence"), ("dt", "exact parent step"),
    ("late", "last record"), ("damage", "corrupt"), ("early-damage", "corrupt.*step 0"),
    ("sequence", "irregular")])
def test_live_resume_refuses_before_capture(tmp_path, mismatch, reason):
    cfg, placement, contract = _archive(tmp_path)
    directory = tmp_path / "partial"
    writer = ps._Writer(directory, cfg, placement, 5, contract.start_time, 0, 60)
    _write_history(writer, contract, range(3))
    writer.close(False)
    if mismatch == "placement":
        placement = replace(placement, i_parent_start=7)
    if mismatch == "dt":
        cfg = replace(cfg, dt=4.8)
    if mismatch == "damage":
        with writer.path.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)[0]
            stream.seek(-1, 2)
            stream.write(bytes([byte ^ 1]))
    if mismatch == "early-damage":
        # Only the last record kept was checked before; every kept one is now.
        _flip(writer.path, ps._header(writer.path)["index"][0])
    if mismatch == "sequence":
        _, pos, length, digest = ps._header(writer.path)["index"][1]
        with writer.path.open("r+b") as stream:
            stream.seek(pos - ps._RECORD.size)
            stream.write(ps._RECORD.pack(61, length, bytes.fromhex(digest)))
    before = writer.path.read_bytes()
    with pytest.raises(ValueError, match=reason):
        ps._Writer(directory, cfg, placement, 5, contract.start_time, 0,
                   30 if mismatch == "stride" else 60,
                   resume_step={"late": 180, "early-damage": 60}.get(mismatch, 120))
    assert writer.path.read_bytes() == before


def test_a_resume_in_a_new_folder_names_the_run_folder(tmp_path):
    """A nested run restarted after its strip began, into a fresh --outdir,
    stopped on 'missing matching child box' with no way out named (a late
    met_em nest restarted after its birth, 1000x800 at 3 km, 15 Dec 2026)."""
    cfg, placement, contract = _archive(tmp_path)
    with pytest.raises(ValueError, match="missing matching child box.*own --outdir"):
        ps._Writer(tmp_path / "fresh", cfg, placement, 5, contract.start_time, 0, 60,
                   resume_step=120)
    assert not (tmp_path / "fresh").exists() or not any((tmp_path / "fresh").iterdir())


def _flip(path, entry):
    _, pos, length, _ = entry
    with path.open("r+b") as stream:
        stream.seek(pos + length - 1)
        byte = stream.read(1)[0]
        stream.seek(pos + length - 1)
        stream.write(bytes([byte ^ 1]))


def _frames(contract, writer):
    fields = []
    for frame in contract.frames:
        with oc._ParentHistory(frame.path) as data:
            fields.append({n: oc._read_record(data, n) for n, *_ in writer.layout})
    return fields


@pytest.mark.parametrize("ending", ["killed", "torn", "sealed", "damaged-after"])
def test_resume_rewrites_records_past_the_checkpoint(tmp_path, ending):
    """A parent killed 45 steps after its checkpoint resumes and appends again.

    The strip writes every 15 steps and the checkpoint lands at step 15.
    Records 30, 45 and 60 already exist when the run is resumed from it.
    """
    cfg, placement, contract = _archive(tmp_path)
    start = contract.start_time
    whole = ps._Writer(tmp_path / "whole", cfg, placement, 5, start, 0, 15)
    fields = _frames(contract, whole)
    for i, snapshot in enumerate(fields):
        whole.capture(snapshot, 15 * i)
    whole.close(True)
    expected = whole.path.read_bytes()

    directory = tmp_path / "killed"
    writer = ps._Writer(directory, cfg, placement, 5, start, 0, 15)
    for i in (0, 1):
        writer.capture(fields[i], 15 * i)
    saved = writer.checkpoint()
    for i in (2, 3, 4):
        writer.capture(fields[i], 15 * i)
    writer.close(ending == "sealed")
    path = writer.path
    if ending == "torn":
        with path.open("ab") as stream:
            stream.write(ps._RECORD.pack(75, 200, bytes(32)) + b"partial")
    if ending == "damaged-after":
        _flip(path, ps._header(path)["index"][3])
    before = path.read_bytes()
    resumed = ps._Writer(directory, cfg, placement, 5, start, 0, 15, resume_step=15)
    assert path.read_bytes() == before
    assert resumed.next_step == 30
    assert resumed.checkpoint() == saved
    for i in (2, 3, 4):
        resumed.capture(fields[i], 15 * i)
    resumed.close(True)
    assert path.read_bytes() == expected


def test_resume_drops_records_past_the_checkpoint_at_launch(tmp_path, monkeypatch):
    """The launch review and the run both admit a strip ahead of the checkpoint."""
    from fractions import Fraction
    from types import SimpleNamespace
    from woof.io import restart

    cfg, placement, contract = _archive(tmp_path)
    parent = replace(cfg, nx=placement.parent_nx, ny=placement.parent_ny)
    root = SimpleNamespace(grid_id=1, run=parent)
    experiment = SimpleNamespace(start_time=contract.start_time, domains=(root,),
                                 dt_exact=lambda grid: Fraction(5), run_seconds=1200)
    args = argparse.Namespace(child_strip=["6,5,36,30,3,5"], strip_steps=15)
    directory = tmp_path / "run"
    checkpoint = dict(config={"nz": cfg.nz}, elapsed_ticks=75, tick_den=1,
                      step_num=5, step_den=1)
    monkeypatch.setattr(restart, "read_restart_header", lambda path: checkpoint)
    with ps.strip_scope(args):
        output = ps.strip_output(directory / "wrfout", parent, contract.start_time, None)
        writer, = output.writers.values()
        fields = _frames(contract, writer)
        for i in (0, 1):
            writer.capture(fields[i], 15 * i)
        checkpoint["parent_strips"] = output.checkpoint()
        for i in (2, 3, 4):
            writer.capture(fields[i], 15 * i)
        output.close(False)
    with ps.strip_scope(args):
        ps.review_strip_restart(experiment, directory, "saved.npz", None)
        replay = ps.strip_output(directory / "segment-001/wrfout", parent,
                                 contract.start_time, None, resume_step=15)
        resumed = replay.writers[placement]
        assert resumed.next_step == 30
        for i in (2, 3, 4):
            resumed.capture(fields[i], 15 * i)
        replay.close(True)
    assert [row[0] for row in ps._header(writer.path)["index"]] == [0, 15, 30, 45, 60]


@pytest.mark.parametrize("num,den,duration,stride", [
    (24, 5, 7200, 12), (60, 13, 7200, 13), (100, 21, 5200, 12), (100, 21, 1300, 7)])
def test_exact_parent_step_survives_checkpoint_and_strip(
        tmp_path, monkeypatch, num, den, duration, stride):
    from fractions import Fraction
    from types import SimpleNamespace
    from woof.io.restart import read_restart_header, write_tree_restart
    from test_restart import _sealed_tree_fixture
    from woof.offline_child_run import _child_boundary_clock
    from woof.downscale import _derive_child_run_config

    step = Fraction(num, den)
    parent = replace(_mp28_child_config(mp=8), nx=112, ny=112, nz=8, dt=float(np.float32(step)),
                     run_seconds=duration)
    root = SimpleNamespace(cfg=SimpleNamespace(run=parent, grid_id=1),
                           grid=SimpleNamespace(latlon_mass=None))
    clock = SimpleNamespace(dt_exact=lambda grid_id: step, start_time=datetime(2023, 3, 31))
    model = SimpleNamespace(root=root, schedule=SimpleNamespace(clock=clock))
    tree, start = _sealed_tree_fixture(
        monkeypatch, forcing_count=2, run_seconds=3600., payload_seed=31,
        run_overrides={"dt": parent.dt})
    tree.schedule.clock.tick_den = den
    tree.schedule.clock.run_ticks = 3600 * den
    for node in tree.walk_parent_first():
        node.clock.tick_den = den
        node.clock.spec.step_ticks = num
        node.clock.ticks = 3600 * den
        node.clock.step_count = node.clock.ticks // num
    checkpoint = write_tree_restart(tmp_path / "checkpoint", tree, start + timedelta(hours=1))
    header = read_restart_header(checkpoint)
    assert (header["step_num"], header["step_den"]) == (num, den)
    assert ps.restart_step(header) == step
    assert header["config"]["dt"] != float(step)
    args = argparse.Namespace(child_strip=["25,25,240,240,3"])
    with ps.strip_scope(args):
        output = ps.tree_strips(model, tmp_path, None)
        writer, = output.writers.values()
        assert writer.stride == stride
        for tick in (0, stride):
            writer.capture({n: np.full((nz, 112 + (s == "y"), 112 + (s == "x")), tick, "f4")
                            for n, s, nz, _ in writer.layout}, tick)
        output.close()
    assert ps._step(ps._header(writer.path)) == step
    dt = ps.point_child_step(writer.path, ps.restart_step(header), 3)
    assert dt == step / 3
    assert ps.point_child_step(None, ps.restart_step(header), 3) == dt
    with pytest.raises(oc.OfflineChildContractError, match="parent step differs: strip"):
        ps.point_child_step(writer.path, step + Fraction(1, 10000), 3)
    interval = stride * step
    assert interval % dt == 0
    health = ps.aligned_interval(60., dt, "health")
    assert Fraction(health).limit_denominator() % dt == 0
    config = _derive_child_run_config(
        asdict(parent), parent={"dx": 960, "dy": 960}, ratio=3, child_nx=240, child_ny=240,
        run_seconds=duration, output_interval_s=num, exact_child_step=dt,
        clock_seconds=(health, float(interval)))
    assert config["dt"] == float(step / 3)
    child = replace(parent, dt=config["dt"])
    bound = _child_boundary_clock(child, lbc_interval_seconds=interval, exact_step=dt,
                                  steps=int(duration / dt), output_steps=3 * den)
    assert Fraction(bound.step_ticks, bound.tick_den) == step / 3


def test_live_restart_rejects_foreign_last_snapshot_at_launch(tmp_path, monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    from woof.io import restart

    cfg, placement, contract = _archive(tmp_path)
    parent = replace(cfg, nx=placement.parent_nx, ny=placement.parent_ny)
    root = SimpleNamespace(grid_id=1, run=parent)
    experiment = SimpleNamespace(start_time=contract.start_time, domains=(root,),
                                 dt_exact=lambda grid: Fraction(5), run_seconds=1200)
    args = argparse.Namespace(child_strip=["6,5,36,30,3,5"], strip_steps=60)
    directory = tmp_path / "run"
    checkpoint = dict(config={"nz": cfg.nz}, elapsed_ticks=600, tick_den=1,
                      step_num=5, step_den=1)
    monkeypatch.setattr(restart, "read_restart_header", lambda path: checkpoint)
    with ps.strip_scope(args):
        output = ps.strip_output(directory / "wrfout", parent, contract.start_time, None)
        writer, = output.writers.values()
        _write_history(writer, contract, range(3))
        checkpoint["parent_strips"] = output.checkpoint()
        with pytest.raises(FileExistsError):
            ps.strip_output(directory / "wrfout", parent, contract.start_time, None,
                            resume_step=120)
        output.close(False)
    with ps.strip_scope(args):
        ps.review_strip_restart(experiment, directory, "saved.npz", None)
        # A replay writes its ordinary output under a new segment.
        replay = ps.strip_output(directory / "segment-001/wrfout", parent,
                                 contract.start_time, None, resume_step=120)
        assert replay.writers[placement].path == writer.path
        replay.close(False)
    before = writer.path.read_bytes()
    checkpoint["parent_strips"][writer.path.name]["sha256"] = "0" * 64
    with ps.strip_scope(args), pytest.raises(ValueError, match="last record checksum"):
        ps.review_strip_restart(experiment, directory, "saved.npz", None)
    assert writer.path.read_bytes() == before
    checkpoint.update(step_num=24, step_den=5)
    with ps.strip_scope(args), pytest.raises(ValueError, match="exact parent step"):
        ps.review_strip_restart(experiment, directory, "saved.npz", None)


def test_live_single_initial_frame_requires_matching_strip(tmp_path):
    cfg, placement, contract = _archive(tmp_path)
    initial = ps.initial_strip_history(
        contract.frames[0].path, contract.physics_binding, contract.interval_seconds)
    assert len(initial.frames) == 1
    with pytest.raises(oc.OfflineChildContractError, match="matching parent strip"):
        ps.select_strip("off", initial, placement, cfg, until_end=True)
    with pytest.raises(oc.OfflineChildContractError, match="matching parent strip"):
        ps.select_strip("auto", initial, replace(placement, i_parent_start=7), cfg)
    strip = ps.select_strip("auto", initial, placement, cfg)
    assert strip.count == 4
    result, _ = ps.strip_boundaries(strip, initial, placement, child_cfg=cfg,
                                    geography=None, backend="cpu")
    assert len(result.boundaries.intervals) == 4


def test_live_append_to_sealed_prefix_and_explicit_child_clock(tmp_path):
    from fractions import Fraction

    cfg, placement, contract = _archive(tmp_path)
    path = tmp_path / "short"
    dt = Fraction(4, 3)
    writer = ps._Writer(path, cfg, placement, 5, contract.start_time, 0, 60, child_dt=dt)
    _write_history(writer, contract, range(3))
    writer.close(True)
    assert ps.point_child_step(writer.path, Fraction(5), 3) == dt
    resumed = ps._Writer(path, cfg, placement, 5, contract.start_time, 0, 60,
                         child_dt=dt, resume_step=120)
    _write_history(resumed, contract, [3, 4])
    resumed.close(True)
    strip = ps.select_strip(writer.path, contract, placement, replace(cfg, dt=float(dt)))
    assert strip.count == 4
    assert ps.point_child_step(strip.path, Fraction(5), 3) == dt
    with pytest.raises(oc.OfflineChildContractError, match="whole child steps"):
        ps.select_strip(strip.path, contract, placement, replace(cfg, dt=1.7))

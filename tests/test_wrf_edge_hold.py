"""An explicit zero must reach the native worker, including an ensemble."""
import pytest


@pytest.mark.parametrize("command", ["run", "go"])
def test_native_edge_zero(command):
    from woof.cli import build_parser
    args = build_parser().parse_args(
        [command, "--wrfinput", "inputs", "--outdir", "forecast",
         "--members", "2", "--edge-hold", "0"])
    assert args.edge_hold == 0.0
    assert build_parser().parse_args(
        [command, "--wrfinput", "inputs", "--outdir", "forecast"]).edge_hold is None


def test_worker_edge_hold():
    from woof.wrfinput_forecast import build_parser
    worker = build_parser()
    flags = ["--wrfinput", "inputs", "--outdir", "forecast", "--edge-hold"]
    assert worker.parse_args([*flags, "2.5"]).edge_hold == 2.5
    for invalid in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            worker.parse_args([*flags, invalid])


def test_wrfgenerated_boundary_selection():
    from woof.ingest.wrfinput import _linear_export_fields
    names = {"qc": "QCLOUD", "qr": "QRAIN", "nr": "QNRAIN", "qv": "QVAPOR"}
    assert _linear_export_fields("", names) == []
    assert _linear_export_fields("hydrometeor LBC arrays are not carried (zero)", names) == []
    supplied = "hydrometeor LBC arrays QRAIN QNRAIN QNICE carry the tables "
    assert _linear_export_fields(
        supplied + "the linear table as prepared (lbc_hydrometeor_envelope_km = 0)",
        names) == ["qr", "nr"]
    with pytest.raises(ValueError, match="already held"):
        _linear_export_fields(supplied + "held as the forecast serves them", names)


def test_go_restates_shared_envelope(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from woof import go_cli
    from woof.wrfinput_go import refuse_unrouted_go_controls
    args = SimpleNamespace(edge_hold=0.)
    refuse_unrouted_go_controls(args)
    cfg = tmp_path / "run.toml"
    payload = {"fetch": {"source": "hrrr", "cycle": "2026-10-29T12"},
               "domain": [{"grid_id": 1, "parent_id": 0}, {"grid_id": 2, "parent_id": 1}]}

    def copy(args, config, table, *, edit, **kwargs):
        edit(payload)
        return cfg, payload

    monkeypatch.setattr(go_cli, "_restated_fetching_config", copy)
    _, edited = go_cli._at_flag_edge_hold(args, cfg, payload)
    assert edited["shared"]["lbc_hydrometeor_envelope_km"] == 0
    assert "lbc_hydrometeor_envelope_km" not in edited["domain"][1]


def test_go_worker_gets_explicit_zero(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from woof import wrfinput_door, wrfinput_forecast, wrfinput_go
    from woof.cli import build_parser
    calls = []
    def resolve(*args, **kwargs):
        calls.append(kwargs["edge_hold"])
        return SimpleNamespace(experiment=SimpleNamespace(start_time=datetime(2024, 1, 1, tzinfo=timezone.utc)))
    def launch(*args, **kwargs):
        calls.append(kwargs["edge_hold"])
        return 0
    monkeypatch.setattr(wrfinput_door, "resolve_wrfinput_run", resolve)
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", launch)
    opts = build_parser().parse_args(["go", "--wrfinput", "inputs", "--outdir", "test",
                                     "--edge-hold", "0", "--run-stamp", "off"])
    assert wrfinput_go.launch(opts) == 0
    assert calls == [0., 0.]


@pytest.mark.parametrize("command", ["go", "ensemble"])
def test_roster_group_forwards_zero_once(command, monkeypatch):
    import sys
    from woof.cli import build_parser
    from woof.ensemble.roster_door import _child_argv
    argv = [command, "config.toml", "--roster", "rows.json", "--edge-hold", "0"]
    args = build_parser().parse_args(argv)
    assert args.edge_hold == 0.
    monkeypatch.setattr(sys, "argv", ["woof", *argv])
    line = _child_argv(args, "group.toml", [{"id": "m1"}], donor=None, per_card=1, outdir=None)
    assert line.count("--edge-hold") == 1
    assert float(line[line.index("--edge-hold") + 1]) == 0.


@pytest.mark.parametrize("layout", ["single", "tree"])
def test_prepared_edge_override(tmp_path, monkeypatch, layout):
    from woof import stage_cli
    from woof import prepared_single_domain_forecast as single
    from woof import prepared_domain_tree_forecast as tree
    from woof.runplan import _run_option, PlanError

    monkeypatch.setattr(stage_cli, "tree_digests", lambda *args: {"experiment_config": "a"*64})
    kwargs = dict(experiment_config=tmp_path/"case.toml", wps_namelist=tmp_path/"namelist.wps",
                  outdir=tmp_path/"out")
    bundle = dict(layout=layout, source="hrrr", document=tmp_path/"proof", head_sha256="b"*64)
    runner = single if layout == "single" else tree
    command = stage_cli.sim_command(bundle, **kwargs, edge_hold=0.)
    assert runner.build_parser().parse_args(command[3:]).edge_hold == 0.
    assert "--edge-hold" not in stage_cli.sim_command(bundle, **kwargs)
    assert _run_option("edge_hold", 0, tmp_path) == 0.
    for value in (-1, True, float("inf")):
        with pytest.raises(PlanError):
            _run_option("edge_hold", value, tmp_path)


def test_member_edge_summary_groups_only_matching_trajectories():
    from types import SimpleNamespace as NS
    from woof.ensemble.recipe_door import _member_edge_notes

    def plan(index, source, km):
        cfg = NS(dx=3000., lbc_hydrometeor_envelope_km=km)
        return NS(member=NS(index=index, trajectory=NS(source=source)),
                  experiment=NS(root=NS(run=cfg)))

    lines = _member_edge_notes([plan(0, "gfs-pressure", 25.), plan(1, "gfs-pressure", 25.),
                                plan(2, "gfs-pressure", 0.), plan(3, "gefs", 25.)])
    # GEFS publishes cloud water alone on its boundary (since 3.0.20; RRFS all five since 3.0.15).
    assert len(lines) == 3
    assert "0, 1" in lines[0] and "5 columns either way" in lines[0]
    assert "2" in lines[1] and "linear table" in lines[1]
    assert "gefs" in lines[2] and "(qc)" in lines[2] and "5 columns either way" in lines[2]


def test_moving_report_keeps_each_segment_edge_receipt():
    from woof.moving_downscale import _moving_edge_record

    field = "lateral_boundary_hydrometeors"
    a = {"envelope_km": 25., "served_fraction_of_source": {"qr": 0.01}}
    b = {"envelope_km": 0., "served_fraction_of_source": {"qr": 1.}}
    assert _moving_edge_record([{field: a}, {field: b}]) == {"by_segment": [a, b]}
    assert _moving_edge_record([{}, {field: b}]) == {"by_segment": [None, b]}
    assert _moving_edge_record([{}]) is None


def _one_column(side):
    import numpy as np
    value = np.zeros((1, 40, 40), dtype="f")
    value[(slice(None), 20) if side in ("west", "east") else (..., 20)] = 1
    return value


def test_ring_reports_weighted_sides_per_member(capsys):
    from types import SimpleNamespace as NS
    import numpy as np
    from woof.ingest import lateral_bc as bc

    def sample(start, end, cells):
        # A deck along the whole edge comes in; a cell one column wide is
        # not served.
        fields = {}
        for side in ("west", "east", "south", "north"):
            value = np.full((1, 40, 40), 0 if side == "east" else 1, dtype="f")
            if side in cells:
                value = _one_column(side)
            fields[side] = NS(value=value, tendency=value * 0, time_law=None)
        iv = NS(start_seconds=start, end_seconds=end, fields={"qr": NS(**fields)})
        return bc._held_host_sides_served(iv, 12)[1]

    bc.reset_hydrometeor_ring_ledger()
    try:
        cfg = NS(dx=3000., specified=True, nested=False, lbc_hydrometeor_envelope_km=6.)
        a = sample(0, 1, {"south"})
        b = sample(1, 3, {"north"})
        z = bc.hydrometeor_ring_receipt(cfg)
        assert z["served_fraction_of_source_by_side"]["qr"] == {
            "west": 1., "east": None, "south": pytest.approx(80 / 81),
            "north": pytest.approx(40 / 42)}
        # Told in words since 3cab79e0bf; the receipt keeps the mass/side names.
        assert "(south edge: rain)" in capsys.readouterr().err
        members = bc.ensemble_hydrometeor_ring_receipt(
            cfg, ("qr",), {1: {(0, 1): a}, 2: {(1, 3): b}})["members"]
        assert members["1"]["near_zero"] == ["qr/south"]
        assert members["2"]["near_zero"] == ["qr/north"]
    finally:
        bc.reset_hydrometeor_ring_ledger()


def test_concurrent_forecasts_keep_separate_ring_receipts(capsys):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from types import SimpleNamespace as NS

    import numpy as np
    from woof.ingest import lateral_bc as bc

    sync = Barrier(2, timeout=20)
    cfg = NS(dx=3000., lbc_hydrometeor_envelope_km=6.)

    def forecast(side):
        bc.reset_hydrometeor_ring_ledger()
        fields = {}
        for name in ("west", "east", "south", "north"):
            value = _one_column(name) if side == name else np.ones((1, 40, 40), dtype="f")
            fields[name] = NS(value=value, tendency=0 * value, time_law=None)
        interval = NS(start_seconds=0, end_seconds=1, fields={"qr": NS(**fields)})
        sync.wait()
        bc._held_host_sides(interval, 12)
        sync.wait()
        return bc.hydrometeor_ring_receipt(cfg)["near_zero"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(forecast, ["south", "west"]))
    assert results == [["qr/south"], ["qr/west"]]
    assert capsys.readouterr().err.count("first boundary interval") == 2

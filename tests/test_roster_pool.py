"""Member pool folders and the pooled collector: frames per member, lattice refusal, lag by valid time, bias rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble import pool as P

LAT = np.linspace(25.0, 33.0, 6)[:, None] * np.ones((1, 7))
LON = np.linspace(-85.0, -75.0, 7)[None, :] * np.ones((6, 1))
REQUESTS = (SimpleNamespace(field="temperature2", units="K"), SimpleNamespace(field="refl", units="dBZ"))


def _write(root, member_ids, start, hours, *, offset=0.0, lat=LAT, engine="regional"):
    for hour in range(hours + 1):
        valid = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
        fields = {"temperature2": np.stack([np.full(LAT.shape, 280.0 + m + hour + offset, np.float32)
                                            for m in range(len(member_ids))]),
                  "refl": np.stack([np.full(LAT.shape, 10.0 * m, np.float32) for m in range(len(member_ids))])}
        P.write_member_frames(root, fields, member_ids=member_ids, valid_time=valid, requests=REQUESTS,
                              latitude=lat, longitude=LON, engine=engine)


def test_each_member_gets_its_own_frames_and_index(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0, 1, 2), start, 2)
    index = json.loads((tmp_path / "pool" / "001" / "pool.json").read_text())
    assert index["schema"] == P.POOL_SCHEMA and index["member_index"] == 1
    assert [row["valid_time"] for row in index["frames"]] == [
        "2026-10-15_12:00:00", "2026-10-15_13:00:00", "2026-10-15_14:00:00"]
    member = P.MemberPool(tmp_path / "pool" / "002")
    values = member.read(start + timedelta(hours=1), ["temperature2", "refl"])
    assert float(values["temperature2"][0, 0]) == 283.0 and float(values["refl"][0, 0]) == 20.0
    lat, lon = member.coordinates()
    assert np.array_equal(lat, LAT.astype(np.float32))
    assert index["lattice_sha256"] == P.lattice_sha256(LAT, LON)


def test_a_changed_frame_is_refused(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0,), start, 0)
    frame = next((tmp_path / "pool" / "000").glob("frame_*.nc"))
    data = bytearray(frame.read_bytes())
    data[len(data) // 2] ^= 0xFF
    frame.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="differs from its pool index"):
        P.MemberPool(tmp_path / "pool" / "000").read(start, ["temperature2"])


def test_the_member_list_reads_folders_with_records_and_refuses_repeats(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "run" / "member-pool", (0, 1), start, 1)
    for index, row in ((0, "m5"), (1, "m6")):
        folder = tmp_path / "run" / "members" / row
        folder.mkdir(parents=True)
        (tmp_path / "run" / "member-pool" / f"{index:03d}").rename(folder / "pool")
        (folder / "roster-member.json").write_text(json.dumps({"row": row, "engine": "regional",
                                                                "cycle": "2026-10-15T12"}))
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps(["run/members/m5", {"pool": "run/members/m6", "lagHours": 0}]))
    members = P.load_members(listing)
    assert [m.identity for m in members] == ["m5", "m6"] and members[0].engine == "regional"
    listing.write_text(json.dumps(["run/members/m5", "run/members/m5"]))
    with pytest.raises(ValueError, match="repeats a member"):
        P.load_members(listing)


def test_pooled_members_on_two_lattices_are_refused(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "a", (0,), start, 0)
    _write(tmp_path / "b", (0,), start, 0, lat=LAT + 0.5)
    members = [P.MemberPool(tmp_path / "a" / "000", identity="a"), P.MemberPool(tmp_path / "b" / "000", identity="b")]
    with pytest.raises(ValueError, match="share one lattice"):
        P.collect(members, tmp_path / "out", renderer=tmp_path / "no-renderer")


def _renderer():
    from woof import rustwx
    try:
        found = rustwx.find_renderer()
        if found is not None:
            rustwx.require_ensemble_diagnostic_reducer(found)
        return found
    except Exception:  # noqa: BLE001 - a renderer-less install skips the drawing test
        return None


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_an_earlier_runs_member_joins_by_valid_time_and_engine_bias_is_removed_only_when_named(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 2)
    _write(tmp_path / "earlier", (0,), start - timedelta(hours=6), 8, offset=1.0, engine="hex")
    members = [P.MemberPool(tmp_path / "now" / "000", identity="m5"),
               P.MemberPool(tmp_path / "now" / "001", identity="m6"),
               P.MemberPool(tmp_path / "earlier" / "000", identity="m8", engine="hex", lag_hours=6)]
    receipt = P.collect(members, tmp_path / "out", start=start, hours=2, renderer=_renderer(),
                        render_products=("mean",))
    assert [frame["valid_time"] for frame in receipt["frames"]] == [
        (start + timedelta(hours=h)).isoformat() for h in range(3)]
    import netCDF4
    products = sorted((tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    with netCDF4.Dataset(products[1]) as data:
        names = [name for name in data.variables if "temperature2" in name and "mean" in name]
        mean = float(np.asarray(data[names[0]][:]).ravel()[0])
    # hour 1: members 281, 282 and the earlier run's hour 7 (280 + 0 + 7 + 1)
    assert mean == pytest.approx((281.0 + 282.0 + 288.0) / 3, abs=1e-4)
    unbiased = P.collect(members, tmp_path / "out-bias", start=start, hours=2, renderer=_renderer(),
                         bias={"hex": {"temperature2": 6.0}}, render_products=("mean",))
    assert unbiased["bias_removed"] == {"hex": {"temperature2": 6.0}}
    products = sorted((tmp_path / "out-bias" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    with netCDF4.Dataset(products[1]) as data:
        mean = float(np.asarray(data[names[0]][:]).ravel()[0])
    assert mean == pytest.approx((281.0 + 282.0 + 282.0) / 3, abs=1e-4)


def test_an_hour_not_every_member_holds_is_refused_by_name(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "a", (0,), start, 2)
    _write(tmp_path / "b", (0,), start, 1)
    members = [P.MemberPool(tmp_path / "a" / "000", identity="a"), P.MemberPool(tmp_path / "b" / "000", identity="b")]
    with pytest.raises(ValueError, match=r"not every member holds 2026-10-15T14Z"):
        P.collect(members, tmp_path / "out", start=start, hours=2, renderer=tmp_path / "no-renderer",
                  only=[start + timedelta(hours=2)])


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_hours_drawn_one_call_at_a_time_match_one_call_over_all(tmp_path):
    """The card-group route draws each pooled hour as the members reach it (--hour): the hours, totals from the product
    start (an earlier run's member re-based) and receipt are those of one call over the window; a drawn hour is kept."""
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 2)
    _write(tmp_path / "earlier", (0,), start - timedelta(hours=6), 8, offset=1.0)
    members = lambda: [P.MemberPool(tmp_path / "now" / "000", identity="m5"),  # noqa: E731
                       P.MemberPool(tmp_path / "now" / "001", identity="m6"),
                       P.MemberPool(tmp_path / "earlier" / "000", identity="m8", lag_hours=6)]
    whole = P.collect(members(), tmp_path / "whole", start=start, hours=2, renderer=_renderer(), render_products=("mean",))
    lines = []
    for hours in ([1], [0], [1, 2]):
        part = P.collect(members(), tmp_path / "hourly", start=start, hours=2, renderer=_renderer(),
                         render_products=("mean",), only=[start + timedelta(hours=h) for h in hours], log=lines.append)
    assert part["frames"] == whole["frames"] and part["accumulations"] == whole["accumulations"]
    assert any("already drawn; kept" in line for line in lines)
    import netCDF4
    a = sorted((tmp_path / "whole" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    b = sorted((tmp_path / "hourly" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    assert [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b):
        with netCDF4.Dataset(x) as d1, netCDF4.Dataset(y) as d2:
            for name in d1.variables:
                assert np.array_equal(np.asarray(d1[name][:]), np.asarray(d2[name][:]), equal_nan=True), name


# ---------------------------------------------------------------- member names, heavy rain, neighbourhoods (3.0.16)
def test_stamps_and_keys_name_a_member_by_its_id_and_label_not_its_place(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    for member in range(5):
        _write(tmp_path / "run", (member,), start, 0)
    folder = tmp_path / "filed" / "m6"
    folder.mkdir(parents=True)
    (tmp_path / "run" / "004").rename(folder / "pool")
    (folder / "roster-member.json").write_text(json.dumps({"row": "m6", "label": "HRRR start, nudge -"}))
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps([{"pool": "run/000", "id": "m1", "label": "HRRR start (control)"},
                                   {"pool": "run/001", "id": "m4"}, {"pool": "run/002", "id": "m5", "label": "M5 RRFS"},
                                   "run/003", "filed/m6"]))
    members = P.load_members(listing)
    assert [m.words for m in members] == ["m1 HRRR start (control)", "m4", "M5 RRFS", "Member 4",
                                          "m6 HRRR start, nudge -"]
    assert [m.identity for m in members] == ["m1", "m4", "m5", "member-003", "m6"]
    listing.write_text(json.dumps([{"pool": "run/000", "id": "m1", "label": "two\nlines"},
                                   {"pool": "run/001", "id": "m2", "label": " "}]))
    assert [m.words for m in P.load_members(listing)] == ["m1 two lines", "m2"]
    listing.write_text(json.dumps([{"pool": "run/000", "id": "m1", "label": 5}]))
    with pytest.raises(ValueError, match="must be text"):
        P.load_members(listing)


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_pooled_maps_name_what_each_members_run_started_from(tmp_path, monkeypatch):
    """Two runs, one started from HRRR and one from ECMWF data: the pooled maps' source line names both and carries
    ECMWF's credit; a label the caller names stands alone, and members that say nothing leave the renderer's stamp."""
    from woof.ensemble import batch_product_output as bpo
    from woof.start_labels import start_label_attrs

    monkeypatch.delenv("WOOF_SOURCE_CREDIT", raising=False)
    start = datetime(2026, 12, 8, tzinfo=timezone.utc)
    seen = []

    class Stop(Exception):
        pass

    def spool(*args, source_label=None, **kwargs):
        seen.append(source_label)
        raise Stop

    monkeypatch.setattr(bpo, "NativeDiagnosticSpool", spool)
    for name, source in (("a", "hrrr"), ("b", "ecmwf-open-data"), ("c", None)):
        for hour in range(2):
            valid = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
            P.write_member_frames(tmp_path / name, {r.field: np.zeros((1, *LAT.shape), np.float32) for r in REQUESTS},
                                  member_ids=(0,), valid_time=valid, requests=REQUESTS, latitude=LAT, longitude=LON,
                                  starts=[start_label_attrs(source, start)] if source else ())
    for names, label in (("abb", None), ("ab", "Mine"), ("c", None)):
        members = [P.MemberPool(tmp_path / name / "000", identity=f"m{i}") for i, name in enumerate(names)]
        with pytest.raises(Stop):
            P.collect(members, tmp_path / "out", start=start, hours=1, renderer=tmp_path / "none", neighbourhood=(),
                      source_label=label)
    assert " and ECMWF IFS start \u00b7 " in seen[0] and seen[0].count("ECMWF, CC BY 4.0") == 1
    assert seen[1:] == ["Mine", None]


def test_a_set_with_a_member_missing_keeps_every_other_members_name(tmp_path):
    """THE BREAKAGE THIS PREVENTS: the aggregate named no member, so the renderer numbered stamps and keys by place and
    the member after a missing one took its number."""
    import netCDF4
    from woof.ensemble.batch_products import _member_stamp_metadata
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1, 2), start, 0)
    members = [P.MemberPool(tmp_path / "now" / "000", identity="m1", label="HRRR start"),
               P.MemberPool(tmp_path / "now" / "002", identity="m4", label="RRFS start")]
    P.collect(members, tmp_path / "out", start=start, hours=0, renderer=_renderer(), render_products=("mean",))
    (product,) = (tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc")
    with netCDF4.Dataset(product) as data:
        rows = json.loads(data.ensemble_member_metadata)
    assert [row["member_label"] for row in rows] == ["m1 HRRR start", "m4 RRFS start"]
    labels, families = _member_stamp_metadata(SimpleNamespace(members=2, member_metadata=rows))
    assert labels == ["m1 HRRR start", "m4 RRFS start"] and families is None


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_a_rosters_hours_drawn_while_it_steps_and_after_it_name_the_members_alike(tmp_path):
    """THE BREAKAGE THIS PREVENTS: the hours drawn while the runs stepped named a member by its id alone and the filed
    members by id and label, so after one failed hourly draw the filed members' hours were refused ("retained ensemble
    spool belongs to another member or product roster") and the rest of the maps were lost."""
    import netCDF4
    from woof.ensemble import roster_door as D
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    roster = SimpleNamespace(name="pair", cycle=start, hours=1)
    config = tmp_path / "case.toml"
    document = {"roster": "pair", "roster_sha256": "0" * 64, "cycle": "2026-10-15T12", "start": "2026-10-15T12", "members": [
        {"member_index": i, "row": row, "label": label, "start": {}, "boundary": {}, "fetch": {}, "hours": 1,
         "keepForLag": False} for i, (row, label) in enumerate((("m1", "HRRR start"), ("m4", "RRFS start")))]}
    plan = config.with_name("case.roster-pair") / "roster-plan.json"
    plan.parent.mkdir()
    plan.write_text(json.dumps(document))
    run = tmp_path / "case-go" / "run-1"
    plans, root = [{"config": str(config), "group": "pair", "rows": ["m1", "m4"]}], tmp_path / "product"
    root.mkdir()
    _write(run / "run" / "member-pool" / "d01", (0, 1), start, 0)
    hourly = D._HourlyPool(roster, plans, root, log=lambda *_: None)
    hourly.poll()
    assert hourly.failed is None and hourly.drawn == {start}
    _write(run / "run" / "member-pool" / "d01", (0, 1), start, 1)
    D.file_members(run, document, log=lambda *_: None)
    hourly.failed = "a frame was not readable"                    # one hourly draw failed: the filed members take over
    assert D._pool_groups(roster, plans, root, config, log=lambda *_: None, hourly=hourly)["frames"] == 2
    for hour in (12, 13):
        with netCDF4.Dataset(root / "pooled" / "d01" / "ensemble" / "products" / f"ensemble_2026-10-15_{hour}-00-00.nc") as data:
            assert [row["member_label"] for row in json.loads(data.ensemble_member_metadata)] == ["m1 HRRR start", "m4 RRFS start"]


#: A 3 km model lattice for the rain sets.  The 40 km chances every pooled set carries need a grid of one spacing with
#: at least two cells in 40 km (batch_products.default_neighbourhood_requests): on LAT and LON (178 by 162 km cells) a
#: renderer that makes the chances drew none, and the test read a field that was not there.
RAIN_LAT = 35.0 + np.arange(6)[:, None] * 0.027 * np.ones((1, 7))
RAIN_LON = -98.0 + np.arange(7)[None, :] * 0.033 * np.ones((6, 1))


def _write_rain(root, start, hours, *, rate, member=0):
    """One member raining ``rate`` mm h-1 from its own start, on every hour."""
    requests = (SimpleNamespace(field="rain_total", units="mm"), SimpleNamespace(field="qpf_1h", units="mm"))
    for hour in range(hours + 1):
        fields = {"rain_total": np.full((1, *RAIN_LAT.shape), rate * hour, np.float32)}
        if hour:
            fields["qpf_1h"] = np.full((1, *RAIN_LAT.shape), rate, np.float32)
        P.write_member_frames(root, fields, member_ids=(member,), requests=requests, latitude=RAIN_LAT,
                              longitude=RAIN_LON,
                              valid_time=(start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S"))


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_every_pooled_set_has_heavy_rain_24_and_48_h_windows_and_neighbourhood_chances(tmp_path):
    import netCDF4
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write_rain(tmp_path / "now", start, 48, rate=2.0)
    _write_rain(tmp_path / "earlier", start - timedelta(hours=6), 54, rate=5.0)
    pools = [P.MemberPool(tmp_path / "now" / "000", identity="m1"),
             P.MemberPool(tmp_path / "earlier" / "000", identity="m8", lag_hours=6)]
    hours = [start + timedelta(hours=h) for h in (12, 23, 24, 48)]
    receipt = P.collect(pools, tmp_path / "out", start=start, hours=48, renderer=_renderer(), only=hours,
                        render_products=("prob",))
    assert "qpf_24h" not in receipt["frames"][1]["fields"] and "qpf_24h" in receipt["frames"][2]["fields"]
    assert "qpf_48h" not in receipt["frames"][2]["fields"] and "qpf_48h" in receipt["frames"][3]["fields"]

    def product(hour):
        token = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H-%M-%S")
        return netCDF4.Dataset(tmp_path / "out" / "d01" / "ensemble" / "products" / f"ensemble_{token}.nc")

    def chances(data, field, kind="probability"):
        amounts = np.round(np.asarray(data[f"{field}_thresholds"][:], np.float64), 1).tolist()
        plane = np.asarray(data[f"{field}_{kind}"][:])
        return dict(zip(amounts, plane.reshape(len(amounts), *plane.shape[-2:])[:, 0, 0].tolist()))

    with product(48) as data:
        # 2 and 5 mm h-1 over the last 24 h and over 48 h; the earlier run's total counts from the product's start.
        assert float(data["qpf_24h_mean"][0, 0]) == pytest.approx((48 + 120) / 2)
        assert float(data["qpf_48h_mean"][0, 0]) == pytest.approx((96 + 240) / 2)
        assert float(data["rain_total_mean"][0, 0]) == pytest.approx((96 + 240) / 2)
        # 254 and 304.8 mm: no member reaches them, so they are not drawn.
        reached = {25.0: 1.0, 50.8: 1.0, 101.6: 0.5, 152.4: 0.5, 203.2: 0.5}
        assert chances(data, "rain_total") == reached
        from woof import rustwx
        if rustwx.ensemble_neighbourhood_native(_renderer()):
            assert chances(data, "rain_total", "nmep") == reached
    drawn = {path.parent.parent.name for path in (tmp_path / "out" / "maps").rglob("*.png")}
    assert {"ens_prob_rain_total_ge_203.2", "ens_prob_qpf_24h_ge_101.6"} <= drawn


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_an_hour_drawn_alone_with_no_start_named_counts_from_the_first_hour_the_members_hold(tmp_path):
    """THE BREAKAGE THIS PREVENTS: with no roster named, totals were counted from the hour asked for, so ``--hour`` drew
    a filed member's rain since the start as zero, titled "0 h total precipitation"."""
    import netCDF4
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    folder = tmp_path / "members" / "m1"
    _write_rain(folder / "pools", start, 3, rate=2.0)
    (folder / "pools" / "000").rename(folder / "pool")
    (folder / "roster-member.json").write_text(json.dumps({"row": "m1", "run_start": "2026-10-15T12"}))
    P.collect([P.MemberPool(folder)], tmp_path / "out", renderer=_renderer(), render_products=("mean",),
              only=[start + timedelta(hours=3)])
    (product,) = (tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc")
    with netCDF4.Dataset(product) as data:
        assert data.totals_since == "2026-10-15_12:00:00"
        assert float(data["rain_total_mean"][0, 0]) == pytest.approx(6.0)


def test_the_lattice_spacing_is_the_ground_distance_and_an_uneven_lattice_is_refused():
    lat = 35.0 + np.arange(40)[:, None] * 0.027 * np.ones((1, 30))
    lon = -98.0 + np.arange(30)[None, :] * 0.033 * np.ones((40, 1))
    assert P.lattice_spacing_m(lat, lon) == pytest.approx(3000.0, rel=0.01)
    with pytest.raises(ValueError, match="one grid spacing"):
        P.lattice_spacing_m(lat, -98.0 + (lon + 98.0) * 1.3)


def test_named_distances_need_a_card_only_with_a_renderer_that_cannot_make_them(tmp_path, monkeypatch):
    from woof import rustwx
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0,), start, 0)

    def none():
        raise ValueError("neighbourhood probabilities are reduced on the GPU and this process has none (none visible)")

    monkeypatch.setattr(P, "_card_free_bytes", none)
    monkeypatch.setattr(rustwx, "ensemble_neighbourhood_native", lambda renderer=None: False)
    with pytest.raises(ValueError, match="reduced on the GPU"):
        P.collect([P.MemberPool(tmp_path / "now" / "000", identity="m1")], tmp_path / "out", start=start, hours=0,
                  renderer=tmp_path / "no-renderer", neighbourhood=(40.0,))
    assert not (tmp_path / "out" / "d01").exists()


def test_the_command_takes_distances_and_heavy_rain(tmp_path, monkeypatch, capsys):
    args = P.build_parser().parse_args(["--members", "a", "--out", "b"])
    assert args.neighbourhood is None and args.heavy_rain is False
    args = P.build_parser().parse_args(["--members", "a", "--out", "b", "--neighbourhood", "--heavy-rain"])
    assert args.neighbourhood == (40.0,) and args.heavy_rain is True
    args = P.build_parser().parse_args(["--members", "a", "--out", "b", "--neighbourhood", "20,40"])
    assert args.neighbourhood == (20.0, 40.0)
    assert P.build_parser().parse_args(["--members", "a", "--out", "b", "--neighbourhood", "none"]).neighbourhood == ()
    for wrong in ("0", "20,20", "near", "-5", "inf"):
        with pytest.raises(SystemExit):
            P.build_parser().parse_args(["--members", "a", "--out", "b", f"--neighbourhood={wrong}"])
    assert "distance in km" in capsys.readouterr().err
    seen = {}
    monkeypatch.setattr(P, "load_members", lambda path: [])
    monkeypatch.setattr(P, "collect", lambda members, out, **kw: seen.update(kw) or {"frames": [], "members": []})
    assert P.main(["--members", "a", "--out", "b", "--neighbourhood", "18.52", "--heavy-rain"]) == 0
    assert seen["neighbourhood"] == (18.52,) and seen["heavy_rain"] is True


def test_heavy_rain_amounts_join_the_default_requests_once():
    from woof.ensemble.batch_products import (DEFAULT_THRESHOLDS, HEAVY_RAIN_THRESHOLDS, default_product_requests,
                                               with_heavy_rain_products)
    plain, _ = default_product_requests(DEFAULT_THRESHOLDS)
    heavy = {request.field: request for request in with_heavy_rain_products(plain)}
    for request in plain:
        if request.field not in HEAVY_RAIN_THRESHOLDS:
            assert heavy[request.field] is request
        else:
            assert heavy[request.field].thresholds[:len(request.thresholds)] == request.thresholds
    assert with_heavy_rain_products(plain) == tuple(plain)     # the default table holds them
    bare = [request for request in plain if request.field in ("refl", "wind10")]
    assert {request.field for request in with_heavy_rain_products(bare)} - {"refl", "wind10"} == set(HEAVY_RAIN_THRESHOLDS)


def test_the_family_door_reads_a_frames_own_reflectivity(tmp_path):
    """A member history's REFD_MAX is the lowest level's maximum since the last frame: zero at the run's first frame
    and, without nwp_diagnostics, at every frame. It stands in only for a history with no reflectivity volume."""
    import netCDF4
    from conftest import requires_netcdf_writer_bridge  # noqa: F401 - the reader bridge is the same build
    from woof.ensemble.family_products import _read_history
    volume = np.full((1, 3, 4, 5), -30.0, np.float32)
    volume[0, 1, 2, 3] = 47.5

    def history(name, window, refl):
        path = tmp_path / name
        with netCDF4.Dataset(path, "w") as out:
            for dim, size in (("Time", None), ("bottom_top", 3), ("south_north", 4), ("west_east", 5)):
                out.createDimension(dim, size)
            plane = ("Time", "south_north", "west_east")
            for field, values in (("XLAT", np.full((1, 4, 5), 35.0)), ("XLONG", np.full((1, 4, 5), -98.0)),
                                  ("RAINNC", np.zeros((1, 4, 5))), ("REFD_MAX", window)):
                out.createVariable(field, "f4", plane)[:] = values
            if refl is not None:
                out.createVariable("REFL_10CM", "f4", ("Time", "bottom_top", "south_north", "west_east"))[:] = refl
        return _read_history(path)["refl"]

    empty, held = np.zeros((1, 4, 5), np.float32), np.full((1, 4, 5), 12.0, np.float32)
    np.testing.assert_array_equal(history("first.nc", empty, volume), volume[0])
    np.testing.assert_array_equal(history("later.nc", held, volume), volume[0])
    np.testing.assert_array_equal(history("no-volume.nc", held, None), held[0])


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_a_field_that_starts_after_the_first_hour_is_drawn_from_its_first_hour(tmp_path):
    # As the run's own collector draws a frame: a field every member supplies at a valid time is drawn
    # there, even when no member had it at the start (a 1 h rain total has no frame at f00). The pooled
    # collector of 2026-12-10 drew only fields present at every hour, which dropped the hourly rain.
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    for hour in range(3):
        valid = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
        fields = {"temperature2": np.stack([np.full(LAT.shape, 280.0 + m + hour, np.float32) for m in range(2)])}
        requests = (REQUESTS[0],)
        if hour:
            fields["refl"] = np.stack([np.full(LAT.shape, 20.0 + 10.0 * m, np.float32) for m in range(2)])
            requests = REQUESTS
        P.write_member_frames(tmp_path / "pool", fields, member_ids=(0, 1), valid_time=valid, requests=requests,
                              latitude=LAT, longitude=LON)
    members = [P.MemberPool(tmp_path / "pool" / "000", identity="a"),
               P.MemberPool(tmp_path / "pool" / "001", identity="b")]
    P.collect(members, tmp_path / "out", start=start, hours=2, renderer=_renderer(), render_products=("mean",))
    import netCDF4
    products = sorted((tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    assert len(products) == 3
    drawn = []
    for path in products:
        with netCDF4.Dataset(path) as data:
            drawn.append(any(name.startswith("refl") for name in data.variables))
    assert drawn == [False, True, True]


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_an_hour_drawn_by_a_call_that_ended_before_its_receipt_is_listed_by_the_next(tmp_path):
    """THE BREAKAGE THIS PREVENTS: the next call kept the finished hour and left it out of pooled-products.json."""
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0, 1), start, 1)
    members = lambda: [P.MemberPool(tmp_path / "pool" / f"{i:03d}", identity=f"m{i}") for i in range(2)]  # noqa: E731
    call = lambda hour: P.collect(members(), tmp_path / "out", start=start, hours=1, renderer=_renderer(),  # noqa: E731
                                  render_products=("mean",), only=[start + timedelta(hours=hour)], log=lambda *_: None)
    drawn = call(0)["frames"]
    (tmp_path / "out" / "pooled-products.json").unlink()          # the first call drew the hour and ended there
    call(1)
    receipt = call(0)
    assert [row["valid_time"] for row in receipt["frames"]] == [
        (start + timedelta(hours=h)).isoformat() for h in (0, 1)]
    kept = receipt["frames"][0]
    assert kept.pop("kept") is True and kept == drawn[0] and kept["maps"] > 0
    assert json.loads((tmp_path / "out" / "pooled-products.json").read_text())["frames"][1] == receipt["frames"][1]


def test_ice_from_before_the_products_start_is_not_in_an_earlier_members_ice(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (21 Dec 2026): a member started 6 h earlier had its rain, snow and freezing rain
    counted from the product's start and its ice from its own, so the maps of ice since the start held the ice of six
    hours before it in those members (1.9 mm radial after 6 h of 1 mm/h at -1 C under a 5 m/s wind)."""
    import woof.ensemble.batch_product_output as output
    from woof.ensemble.ice_accretion import FIELDS
    start = datetime(2025, 1, 6, 12, tzinfo=timezone.utc)
    requests = tuple(SimpleNamespace(field=name, units="mm") for name in FIELDS)

    def write(folder, began):
        for hour in range(int((start - began).total_seconds() // 3600), int((start - began).total_seconds() // 3600) + 3):
            valid = (began + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
            P.write_member_frames(folder, {"freezing_rain_total": np.full((1, 6, 7), hour * 1.0, np.float32),
                "ice_accretion_horizontal": np.full((1, 6, 7), hour * 0.5, np.float32),
                "ice_accretion": np.full((1, 6, 7), hour * 0.25, np.float32)}, member_ids=(0,), valid_time=valid,
                requests=requests, latitude=LAT, longitude=LON)
        return folder / "000"

    seen = {}

    class Spool:
        frames = {}
        def __init__(self, root, **_): pass
        def submit(self, fields, *, valid_time, **_): seen[valid_time] = {k: np.array(v) for k, v in fields.items()}
        def finish(self, *_, **__): return {}
        def flush_manifest(self): pass

    monkeypatch.setattr(output, "NativeDiagnosticSpool", Spool)
    monkeypatch.setattr("woof.rustwx.ensemble_neighbourhood_native", lambda _renderer: True)
    here = P.MemberPool(write(tmp_path / "now", start), identity="m1")
    earlier = P.MemberPool(write(tmp_path / "earlier", start - timedelta(hours=6)), identity="m7", lag_hours=6)
    P.collect([here, earlier], tmp_path / "out", start=start, hours=2, renderer=tmp_path / "none", neighbourhood=(),
              log=lambda *_: None)
    assert set(FIELDS) <= set(P.CUMULATIVE_FIELDS)
    for hour in range(3):
        planes = seen[(start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")]
        for name in FIELDS:
            assert np.array_equal(planes[name][0], planes[name][1]), (hour, name, planes[name][:, 0, 0])


def test_24_h_snowfall_of_a_set_with_an_earlier_start_is_counted_from_the_totals(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): each member files its 24 h snowfall at its own hours 24, 30, 36 ..., so
    beside a member begun 3 h earlier no hour was held by every member and the set drew none at all."""
    import woof.ensemble.batch_product_output as output
    start = datetime(2026, 1, 24, 12, tzinfo=timezone.utc)
    names = ("snow_10to1_total", "snow_10to1_24h")
    requests = tuple(SimpleNamespace(field=name, units="mm") for name in names)

    def write(folder, began, hours, rate):
        for hour in range(hours + 1):
            fields = {"snow_10to1_total": np.full((1, 6, 7), hour * rate, np.float32)}
            if hour >= 24 and hour % 6 == 0:
                fields["snow_10to1_24h"] = np.full((1, 6, 7), 24 * rate, np.float32)
            P.write_member_frames(folder, fields, member_ids=(0,), requests=requests, latitude=LAT, longitude=LON,
                                  valid_time=(began + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S"))
        return folder / "000"

    seen = {}

    class Spool:
        frames = {}
        def __init__(self, root, **_): pass
        def submit(self, fields, *, valid_time, **_): seen[valid_time] = {k: np.array(v) for k, v in fields.items()}
        def finish(self, *_, **__): return {}
        def flush_manifest(self): pass

    monkeypatch.setattr(output, "NativeDiagnosticSpool", Spool)
    monkeypatch.setattr("woof.rustwx.ensemble_neighbourhood_native", lambda _renderer: True)
    here = P.MemberPool(write(tmp_path / "now", start, 36, 1.0), identity="m1")
    earlier = P.MemberPool(write(tmp_path / "earlier", start - timedelta(hours=3), 39, 2.0), identity="m7", lag_hours=3)
    receipt = P.collect([here, earlier], tmp_path / "out", start=start, hours=36, renderer=tmp_path / "none",
                        neighbourhood=(), log=lambda *_: None)
    drawn = [hour for hour in range(37)
             if "snow_10to1_24h" in seen[(start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")]]
    assert drawn == [24, 30, 36]
    plane = seen["2026-01-25_18:00:00"]["snow_10to1_24h"]
    assert plane[0].max() == plane[0].min() == 24 and plane[1].max() == plane[1].min() == 48
    # The lead of each member is counted from its own start.
    assert receipt["frames"][24]["member_leads_hours"] == {"m1": 24, "m7": 27}


def test_one_folder_under_two_names_is_not_two_members(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0,), start, 0)
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps([{"pool": "pool/000", "id": "m1"}, {"pool": "pool/000", "id": "m2"}]))
    with pytest.raises(ValueError, match="m1 and m2 name one folder"):
        P.load_members(listing)


@pytest.mark.parametrize("said_by", ["its record", "the member list"])
def test_a_member_begun_after_the_products_start_is_refused(tmp_path, said_by):
    """Its totals miss the hours before it began, and stood beside the others' as if they did not."""
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    pools = []
    for name, began in (("m1", start), ("m2", start + timedelta(hours=2))):
        folder = tmp_path / "members" / name
        _write(folder / "pools", (0,), began, 4 - (began - start).seconds // 3600)
        (folder / "pools" / "000").rename(folder / "pool")
        if said_by == "its record":
            (folder / "roster-member.json").write_text(json.dumps({"row": name, "run_start": f"{began:%Y-%m-%dT%H}"}))
            pools.append(P.MemberPool(folder))
        else:
            pools.append(P.MemberPool(folder / "pool", identity=name, lag_hours=-((began - start).seconds // 3600)))
    with pytest.raises(ValueError, match="m2 began at 2026-10-15T14Z, after the product's start"):
        P.collect(pools, tmp_path / "out", start=start, hours=4, renderer=tmp_path / "none", log=lambda *_: None)


def test_an_earlier_member_the_list_does_not_call_earlier_counts_from_the_products_start(tmp_path, monkeypatch):
    """Its own frame at the product's start holds rain from before it: the map titled "since 12Z" added that rain."""
    from woof.ensemble import batch_product_output as output
    from woof.ensemble.batch_products import PRODUCT_THRESHOLDS, default_product_requests
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    requests = tuple(r for r in default_product_requests(PRODUCT_THRESHOLDS)[0] if r.field == "rain_total")

    def write(folder, before):
        for hour in range(3):
            P.write_member_frames(folder, {"rain_total": np.full((1, 6, 7), before + hour, np.float32)}, member_ids=(0,),
                                  requests=requests, latitude=LAT, longitude=LON,
                                  valid_time=(start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S"))
        return folder / "000"

    seen = {}

    class Spool:
        frames = {}
        def __init__(self, root, **_): pass
        def submit(self, fields, *, valid_time, **_): seen[valid_time] = {k: np.array(v) for k, v in fields.items()}
        def finish(self, *_, **__): return {}
        def flush_manifest(self): pass

    monkeypatch.setattr(output, "NativeDiagnosticSpool", Spool)
    monkeypatch.setattr("woof.rustwx.ensemble_neighbourhood_native", lambda _renderer: True)
    receipt = P.collect([P.MemberPool(write(tmp_path / "now", 0.0), identity="m1"),
                         P.MemberPool(write(tmp_path / "earlier", 9.0), identity="m7")],
                        tmp_path / "out", start=start, hours=2, renderer=tmp_path / "none", neighbourhood=(),
                        log=lambda *_: None)
    assert [plane.max() for plane in seen["2026-10-15_14:00:00"]["rain_total"]] == [2.0, 2.0]
    assert receipt["accumulations"]["rebased"] == [{"id": "m7", "run_start": None, "fields": ["rain_total"]}]
    # When it began is not known, only that it was before the product's start.
    assert receipt["frames"][2]["member_leads_hours"] == {"m1": 2, "m7": None}


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_the_hours_a_lost_member_did_not_reach_are_drawn_from_the_others(tmp_path):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): a set drew only the hours every member held, so one that failed after hour 1 cost
    the others every later map."""
    import netCDF4
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    for index, hours in enumerate((3, 1, 3, 3)):
        _write(tmp_path / f"r{index}", (0,), start, hours, offset=10.0 * index)
    listing = tmp_path / "list.json"
    rows = [{"pool": f"r{index}/000", "id": f"m{index + 1}"} for index in range(4)]
    listing.write_text(json.dumps([*rows, {"id": "m5", "label": "never ran", "finished": False}]))
    rows[1]["finished"] = False
    listing.write_text(json.dumps(rows))
    receipt = P.collect(P.load_members(listing), tmp_path / "out", start=start, hours=3, renderer=_renderer(),
                        render_products=("mean", "postage"))
    assert [row.get("members_left_out") for row in receipt["frames"]] == [None, None, ["m2"], ["m2"]]
    assert [row["valid_time"][11:13] for row in receipt["missing"]] == ["14", "15"]
    assert [row.get("finished", True) for row in receipt["members"]] == [True, False, True, True]
    for hour, held, planned in ((13, 4, None), (14, 3, 4)):
        with netCDF4.Dataset(tmp_path / "out" / "d01" / "ensemble" / "products" / f"ensemble_2026-10-15_{hour}-00-00.nc") as data:
            assert int(data.ensemble_members) == held and getattr(data, "ensemble_members_planned", None) == planned
            wanted = np.mean([280.0 + hour - 12 + 10.0 * i for i in range(4) if held == 4 or i != 1])
            assert np.allclose(data["temperature2_mean"][:], wanted)
            names = [row["member_label"] for row in json.loads(data.ensemble_member_metadata)]
            assert names == [f"m{i + 1}" for i in range(4) if held == 4 or i != 1]


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_a_member_that_left_no_fields_is_counted_and_not_drawn(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 1)
    folder = tmp_path / "lost"
    folder.mkdir()
    (folder / "roster-member.json").write_text(json.dumps({"row": "m2", "label": "RRFS start", "outcome": "failed", "held": None}))
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps(["now/000", "lost", "now/001", {"id": "m4", "finished": False}]))
    members = P.load_members(listing)
    assert [m.words for m in members] == ["Member 1", "m2 RRFS start", "Member 2", "m4"]
    receipt = P.collect(members, tmp_path / "out", start=start, hours=1, renderer=_renderer(), render_products=("mean",))
    assert [row["members_left_out"] for row in receipt["frames"]] == [["m2", "m4"]] * 2
    assert [row["pool"] is None for row in receipt["members"]] == [False, True, False, True]


def test_a_run_start_with_minutes_is_read_and_said_with_them(tmp_path):
    start = datetime(2026, 10, 15, 21, tzinfo=timezone.utc)
    _write(tmp_path / "late" / "p", (0,), start + timedelta(hours=1), 1)
    (tmp_path / "late" / "p" / "000").rename(tmp_path / "late" / "pool")
    (tmp_path / "late" / "roster-member.json").write_text(json.dumps({"row": "m2", "run_start": "2026-10-15T21:30"}))
    member = P.MemberPool(tmp_path / "late")
    assert member.run_start() == start + timedelta(minutes=30)
    _write(tmp_path / "now", (0,), start, 2)
    with pytest.raises(ValueError, match="m2 began at 2026-10-15T21:30Z, after the product's start 2026-10-15T21Z"):
        P.collect([P.MemberPool(tmp_path / "now" / "000", identity="m1"), member], tmp_path / "out", start=start, hours=2,
                  renderer=tmp_path / "none")


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_an_hour_whose_draw_failed_is_drawn_by_the_next_call(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): the failed draw left the hour filed, and every later call ended with "diagnostic
    member/time was already submitted": the set had no further map."""
    from woof.ensemble.batch_product_output import NativeDiagnosticSpool
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 1)
    members = [P.MemberPool(tmp_path / "now" / f"{i:03d}", identity=f"m{i}") for i in range(2)]
    draw = dict(start=start, hours=1, renderer=_renderer(), render_products=("mean",))
    P.collect(members, tmp_path / "out", only=[start], **draw)
    with monkeypatch.context() as broken:
        def full(*args, **kwargs):
            raise OSError("No space left on device")
        broken.setattr(NativeDiagnosticSpool, "finish", full)
        with pytest.raises(OSError, match="No space left"):
            P.collect(members, tmp_path / "out", only=[start + timedelta(hours=1)], **draw)
    receipt = P.collect(members, tmp_path / "out", only=[start, start + timedelta(hours=1)], **draw)
    assert [row.get("kept", False) for row in receipt["frames"]] == [False, False] and len(receipt["frames"]) == 2
    assert all(row["products"] for row in receipt["frames"])

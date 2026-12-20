"""verify-ensemble (experimental): synthetic ensembles whose answers are known, scored by the Rust scorer
(``rw_verify --ensemble-score``) and through the front door."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from woof.verify.ensemble import native

# No skip: these tests need the rw_verify built from this tree (cargo build --release in tools/rustwx), and without it,
# or with one from before the scorer, they fail by name (native.binary) rather than vanish from a green leg.

NY, NX, NL = 60, 60, 4


def _spec(tmp, members, obs_rows, obs_err=0.0, events=(), extra=()):
    lines = [("dims", NL, NY, NX), ("leads", ",".join(str(h) for h in range(NL))), ("seed", 7)]
    for mid in members:
        lines.append(("member", mid, "test"))
    lines += list(extra)
    for mid, arr in members.items():
        p = tmp / f"{mid}.f32"
        arr.astype(np.float32).tofile(p)
        lines.append(("field", "x", mid, p))
    pts = tmp / "pts.tsv"
    pts.write_text("".join(f"{l}\tS{j}_{i}\t{j}\t{i}\t{v}\n" for l, j, i, v in obs_rows))
    lines.append(("points", "x", pts, obs_err, 0, "u"))
    lines += list(events)
    spec = tmp / "spec.tsv"
    spec.write_text("".join("\t".join(str(x) for x in r) + "\n" for r in lines))
    out = tmp / "out.json"
    native.run("score", spec, out)
    return json.loads(out.read_text())


def _groups(members, kind="ensemble"):
    return [("group", "ens", kind, ",".join(members))]


def _case(seed, n, obs_err=0.0, member_sd=1.0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 3, (NL, NY, NX))
    members = {f"m{k}": mu + rng.normal(0, member_sd, mu.shape) for k in range(n)}
    truth = mu + rng.normal(0, 1.0, mu.shape)
    obs = truth + rng.normal(0, obs_err, mu.shape) if obs_err else truth
    rows = [(l, j, i, obs[l, j, i]) for l in range(NL) for j in range(NY) for i in range(NX)]
    return members, rows


def test_reliable_ensemble_is_flat_with_spread_equal_to_error(tmp_path):
    members, rows = _case(1, 10)
    r = _spec(tmp_path, members, rows, extra=_groups(members))["groups"]["ens"]["points"]["x"]["all"]
    assert r["n"] == NL * NY * NX
    assert abs(r["spread_error_ratio_corrected"] - 1.0) < 0.03
    bins = np.array(r["rank"], float)
    expected = bins.sum() / bins.size
    chi2 = ((bins - expected) ** 2 / expected).sum()
    assert chi2 < 30.0  # 10 degrees of freedom: p(chi2 > 30) < 0.001
    assert r["rank_outer_over_flat"] < 1.1


def test_observation_error_in_quadrature(tmp_path):
    # Members carry the forecast uncertainty only; observations add an error of 0.8. With the error named, spread
    # with observation error equals the error and the perturbed ranks are flat; without it the ensemble looks narrow.
    members, rows = _case(2, 12, obs_err=0.8)
    named = _spec(tmp_path, members, rows, obs_err=0.8, extra=_groups(members))["groups"]["ens"]["points"]["x"]["all"]
    assert abs(named["spread_error_ratio_corrected"] - 1.0) < 0.03
    assert named["rank_outer_over_flat"] < 1.15
    bare = _spec(tmp_path, members, rows, obs_err=0.0, extra=_groups(members))["groups"]["ens"]["points"]["x"]["all"]
    assert bare["spread_error_ratio_corrected"] < 0.85
    assert bare["rank_outer_over_flat"] > 1.3


def test_constant_ensemble_has_zero_spread_and_outer_ranks(tmp_path):
    members, rows = _case(3, 8)
    same = {k: members["m0"] for k in members}
    r = _spec(tmp_path, same, rows, extra=_groups(same))["groups"]["ens"]["points"]["x"]["all"]
    assert r["spread"] == 0.0
    assert r["rank"][0] + r["rank"][-1] == r["n"]
    # CRPS of identical members is the absolute error.
    assert r["crps"] == pytest.approx(r["mae"], rel=1e-6)


def test_one_member_crps_is_mae_and_bias_rmse_exact(tmp_path):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (NL, NY, NX))
    rows = [(l, j, i, x[l, j, i] - 0.5) for l in range(NL) for j in range(NY) for i in range(NX)]
    r = _spec(tmp_path, {"a": x}, rows, extra=_groups(["a"], "deterministic"))["groups"]["ens"]["points"]["x"]
    assert r["all"]["bias"] == pytest.approx(0.5, abs=1e-5)
    assert r["all"]["rmse"] == pytest.approx(0.5, abs=1e-5)
    assert r["all"]["crps"] == pytest.approx(0.5, abs=1e-5)
    assert [x["lead"] for x in r["leads"]] == list(range(NL))


def test_gridded_events_perfect_and_climatology(tmp_path):
    rng = np.random.default_rng(5)
    field = (rng.random((NL, NY, NX)) > 0.9) * 50.0
    obs = tmp_path / "obs.f32"
    field.astype(np.float32).tofile(obs)
    perfect = {f"m{k}": field for k in range(4)}
    ev = [("event", "storm", "x", obs, 35, 35, "ge", "0,2", "1,5", "-")]
    g = _spec(tmp_path, perfect, [(0, 1, 1, 0.0)], events=ev, extra=_groups(perfect))["groups"]["ens"]["events"]["storm"]
    assert g["nmep"]["0"]["all"]["brier"] == 0.0 and g["nmep"]["0"]["all"]["roc_area"] == pytest.approx(1.0)
    assert all(r["efss"] == pytest.approx(1.0) for r in g["fss"]["5"]["leads"])
    assert all(r["dispersion_fss"] == pytest.approx(1.0) for r in g["fss"]["5"]["leads"])
    # Members unrelated to the observations: no skill against the sample's own frequency.
    noise = {f"m{k}": (rng.random((NL, NY, NX)) > 0.9) * 50.0 for k in range(20)}
    g = _spec(tmp_path, noise, [(0, 1, 1, 0.0)], events=ev, extra=_groups(noise))["groups"]["ens"]["events"]["storm"]
    allr = g["nmep"]["0"]["all"]
    assert abs(allr["base_rate"] - 0.1) < 0.02
    assert abs(allr["roc_area"] - 0.5) < 0.03
    assert allr["bss"] < 0.02


def test_locate_moves_coastal_station_to_land_and_drops_offshore(tmp_path):
    lat, lon = np.meshgrid(np.linspace(28, 29, NY), np.linspace(-97, -96, NX), indexing="ij")
    land = (lon < -96.5).astype(np.float32)
    for name, a in (("lat", lat), ("lon", lon), ("land", land)):
        a.astype(np.float32).tofile(tmp_path / f"{name}.f32")
    dx_km = 111.0 * (1.0 / (NX - 1)) * np.cos(np.radians(28.5))
    st = tmp_path / "st.tsv"
    st.write_text("inland\t28.5\t-96.8\tland\ncoast\t28.5\t-96.49\tland\nsea\t28.5\t-96.2\tland\nbuoy\t28.5\t-96.2\twater\n")
    out = tmp_path / "loc.tsv"
    native.run("locate", tmp_path / "lat.f32", tmp_path / "lon.f32", NY, NX, st, out, 5.0, 2, "nearest-land",
               tmp_path / "land.f32", 1.5 * dx_km)
    got = {r.split("\t")[0]: r.split("\t")[4] for r in out.read_text().splitlines()}
    assert got == {"inland": "kept", "coast": "moved", "sea": "dropped-water", "buoy": "kept"}


def test_front_door_npz_members_and_asos(tmp_path):
    """The whole tool: two members as extracts, stations from an IEM-format CSV, a lagged member aligned by time."""
    from woof.verify.ensemble.core import run
    lat, lon = np.meshgrid(np.linspace(34, 36, 50), np.linspace(-99, -96, 50), indexing="ij")
    init = datetime(2026, 5, 20, 6)
    rng = np.random.default_rng(9)
    truth = 270 + rng.normal(0, 2, (4, 50, 50))
    paths = []
    for k, start in enumerate((init, init - timedelta(hours=1))):
        times = [start + timedelta(hours=h) for h in range(5)]
        t2 = np.stack([truth[min(3, max(0, int((t - init).total_seconds() // 3600)))] + 0.5 * k for t in times])
        p = tmp_path / f"m{k}.npz"
        np.savez(p, lat=lat, lon=lon, land=np.ones_like(lat), times=np.array([f"{t:%Y-%m-%d_%H}" for t in times]),
                 t2=t2, td2=t2 - 5, ws10=np.full_like(t2, 3.0), refc=np.zeros_like(t2), rain=np.zeros_like(t2))
        paths.append(p)
    with open(tmp_path / "asos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "valid", "lon", "lat", "elevation", "tmpf", "dwpf", "drct", "sknt", "gust"])
        for h in range(4):
            for s, (j, i) in enumerate(((20, 20), (25, 30), (30, 22))):
                k = (truth[h, j, i] - 273.15) * 9 / 5 + 32
                w.writerow([f"S{s}", f"{init + timedelta(hours=h, minutes=5):%Y-%m-%d %H:%M}", lon[j, i], lat[j, i], 300,
                            f"{k:.3f}", f"{k - 9:.3f}", 180, 6, "M"])
    members = {"name": "synthetic", "init": "2026-05-20T06", "hours": 3,
               "members": [{"id": "a", "engine": "regional", "kind": "npz-extract", "path": str(paths[0])},
                           {"id": "lag", "engine": "hex", "kind": "npz-extract", "path": str(paths[1])}]}
    obs = {"asos": {"csv": [str(tmp_path / "asos.csv")]}, "edgeCells": 2, "stationMaxKm": 10}
    doc = run(members, {}, obs, tmp_path / "out", log=lambda s: None)
    g = doc["groups"]
    assert set(g) >= {"synthetic", "synthetic [regional]", "synthetic [hex]", "member a", "member lag"}
    a = g["member a"]["points"]["t2"]["all"]
    assert a["n"] == 12 and abs(a["bias"]) < 0.01            # 3 stations x 4 hours, the member is the truth
    lag = g["member lag"]["points"]["t2"]["all"]
    assert lag["bias"] == pytest.approx(0.5, abs=0.01)       # aligned by valid time, not by its own lead
    deb = g["synthetic"]["points"]["t2_debiased"]["all"]
    assert abs(deb["bias"]) < 0.01                           # each engine's own mean error removed
    assert (tmp_path / "out" / "scores.json").exists() and (tmp_path / "out" / "points.csv").exists()
    assert any((tmp_path / "out" / "charts").glob("points-t2.png"))


def test_pool_frames_on_another_grid_are_put_on_the_lattice(tmp_path):
    """A hex member's pool export (.npz frames, WRF names, valid_time key) on a finer grid than the lattice member."""
    from woof.verify.ensemble.core import run
    init = datetime(2026, 6, 18, 12)
    lat, lon = np.meshgrid(np.linspace(28, 30, 40), np.linspace(-97, -95, 40), indexing="ij")
    flat, flon = np.meshgrid(np.linspace(27.9, 30.1, 120), np.linspace(-97.1, -94.9, 120), indexing="ij")
    field = lambda la, lo: 290 + 2 * (la - 29) + (lo + 96)  # noqa: E731 - smooth, so nearest cells agree closely
    np.savez(tmp_path / "anchor.npz", lat=lat, lon=lon, land=np.ones_like(lat), times=np.array([f"{init:%Y-%m-%d_%H}"]),
             t2=field(lat, lon)[None], td2=field(lat, lon)[None] - 3, ws10=np.ones((1, 40, 40)))
    pool = tmp_path / "pool"
    pool.mkdir()
    np.savez(pool / "f000.npz", latitude=flat, longitude=flon, dx_m=np.asarray(2000.0),
             valid_time=np.asarray(f"{init:%Y-%m-%dT%H}:00:00"), T2=field(flat, flon) + 1.0,
             Q2=np.full_like(flat, 0.01), PSFC=np.full_like(flat, 1e5), U10=np.ones_like(flat), V10=np.zeros_like(flat),
             LTG3_MAX=np.zeros_like(flat), RAINNC=np.zeros_like(flat))
    with open(tmp_path / "asos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "valid", "lon", "lat", "elevation", "tmpf", "dwpf", "drct", "sknt", "gust"])
        for s, (j, i) in enumerate(((15, 15), (20, 25), (25, 18))):
            k = (field(lat[j, i], lon[j, i]) - 273.15) * 9 / 5 + 32
            w.writerow([f"S{s}", f"{init:%Y-%m-%d %H:%M}", lon[j, i], lat[j, i], 5, f"{k:.4f}", f"{k - 5:.4f}", 90, 2, 30])
    members = {"name": "pooled", "init": f"{init:%Y-%m-%dT%H}", "hours": 0, "lattice": {"member": "arwen"},
               "members": [{"id": "arwen", "engine": "regional", "kind": "npz-extract", "path": str(tmp_path / "anchor.npz"), "dxKm": 5.7},
                           {"id": "hex", "engine": "hex", "kind": "pool", "path": str(pool)}]}
    doc = run(members, {}, {"asos": {"csv": [str(tmp_path / "asos.csv")]}, "edgeCells": 2, "stationMaxKm": 6},
              tmp_path / "out", log=lambda s: None)
    hexrow = next(m for m in doc["members"] if m["id"] == "hex")
    assert hexrow["regridded"] and "ltg3" in hexrow["fields"] and "gust" not in hexrow["fields"]
    h = doc["groups"]["member hex"]["points"]["t2"]["all"]
    assert h["n"] == 3 and abs(h["bias"] - 1.0) < 0.05
    assert doc["groups"]["pooled [hex]"]["members"] == ["hex"]


def test_roster_run_rows_and_the_reused_member(tmp_path):
    """A roster run: rows read from members/<row id>/pool or wrfout; the reuse row from the earlier run, same engine."""
    from woof.verify.ensemble.members import expand_roster
    roster = {"schema": "gpuwm.roster.v1", "rows": [
        {"id": "m1", "engine": "hex", "label": "HRRR start"}, {"id": "m2", "engine": "regional"},
        {"id": "m8", "engine": "reuse", "from": {"cycleLagHours": 6, "row": "m1"}}]}
    (tmp_path / "roster.json").write_text(json.dumps(roster))
    for run, row, sub in (("now", "m1", "pool"), ("now", "m2", "wrfout"), ("before", "m1", "pool")):
        (tmp_path / run / "members" / row / sub).mkdir(parents=True)
    rows = expand_roster({"kind": "roster-run", "path": str(tmp_path / "now"), "roster": str(tmp_path / "roster.json"),
                          "previous": str(tmp_path / "before")})
    got = {r["id"]: (r["engine"], r["kind"], r["path"].split(str(tmp_path))[1]) for r in rows}
    assert got == {"m1": ("hex", "pool", "/now/members/m1/pool"), "m2": ("regional", "wrfout", "/now/members/m2/wrfout"),
                   "m8": ("hex", "pool", "/before/members/m1/pool")}


def _smooth(la, lo):
    return 290 + 2 * (la - 29) + (lo + 96)


def _asos(path, lat, lon, cells, init, hours=1):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "valid", "lon", "lat", "elevation", "tmpf", "dwpf", "drct", "sknt", "gust"])
        for h in range(hours):
            for s, (j, i) in enumerate(cells):
                k = (_smooth(lat[j, i], lon[j, i]) - 273.15) * 9 / 5 + 32
                w.writerow([f"S{s}", f"{init + timedelta(hours=h):%Y-%m-%d %H:%M}", lon[j, i], lat[j, i], 5,
                            f"{k:.4f}", f"{k - 5:.4f}", 90, 2, 30])


def test_regional_member_pool_with_its_coordinates_file(tmp_path):
    """woof's member pool (gpuwm.member-pool.v1, the regional roster door): frames listed in pool.json, XLAT/XLONG
    only in coordinates.nc, the collector's field names. A roster run's regional rows are read from it."""
    import netCDF4
    from woof.verify.ensemble.core import run
    init = datetime(2025, 6, 11, 18)
    lat, lon = np.meshgrid(np.linspace(28, 30, 40), np.linspace(-97, -95, 40), indexing="ij")
    pool = tmp_path / "run" / "members" / "m2" / "pool"
    pool.mkdir(parents=True)
    with netCDF4.Dataset(pool / "coordinates.nc", "w") as d:
        d.createDimension("south_north", 40)
        d.createDimension("west_east", 40)
        d.createVariable("XLAT", "f4", ("south_north", "west_east"))[:] = lat
        d.createVariable("XLONG", "f4", ("south_north", "west_east"))[:] = lon
    frames = []
    for h in range(2):
        stamp = f"{init + timedelta(hours=h):%Y-%m-%d_%H:%M:%S}"
        name = f"frame_{stamp.replace(':', '-')}.nc"
        with netCDF4.Dataset(pool / name, "w") as d:
            d.createDimension("south_north", 40)
            d.createDimension("west_east", 40)
            d.setncattr("valid_time", stamp)
            d.createVariable("temperature2", "f4", ("south_north", "west_east"))[:] = _smooth(lat, lon) + 0.25
            d.createVariable("wind10", "f4", ("south_north", "west_east"))[:] = np.full_like(lat, 2.0)
        frames.append({"valid_time": stamp, "path": name, "sha256": "-", "fields": ["temperature2", "wind10"]})
    (pool / "pool.json").write_text(json.dumps({"schema": "gpuwm.member-pool.v1", "member_index": 0,
                                                "coordinates": {"path": "coordinates.nc", "sha256": "-"},
                                                "frames": frames}))
    (tmp_path / "roster.json").write_text(json.dumps({"schema": "gpuwm.roster.v1",
                                                      "rows": [{"id": "m2", "engine": "regional"}]}))
    _asos(tmp_path / "asos.csv", lat, lon, ((15, 15), (20, 25), (25, 18)), init, hours=2)
    members = {"name": "r", "init": f"{init:%Y-%m-%dT%H}", "hours": 1,
               "expand": [{"kind": "roster-run", "path": str(tmp_path / "run"), "roster": str(tmp_path / "roster.json")}]}
    doc = run(members, {}, {"asos": {"csv": [str(tmp_path / "asos.csv")]}, "edgeCells": 2, "stationMaxKm": 6},
              tmp_path / "out", log=lambda s: None)
    m2 = doc["groups"]["r"]["points"]["t2"]["all"]
    assert m2["n"] == 6 and m2["bias"] == pytest.approx(0.25, abs=0.01)


def test_a_roster_row_with_nothing_to_read_is_recorded(tmp_path):
    """A row whose member did not run (its source cycle not posted, a failed member) and a reuse row with no earlier
    run are scored without, and named in scores.json, not dropped unseen."""
    from woof.verify.ensemble.core import run
    init = datetime(2025, 6, 11, 18)
    lat, lon = np.meshgrid(np.linspace(28, 30, 40), np.linspace(-97, -95, 40), indexing="ij")
    pool = tmp_path / "run" / "members" / "m1" / "pool"
    pool.mkdir(parents=True)
    np.savez(pool / "f000.npz", latitude=lat, longitude=lon, valid_time=np.asarray(f"{init:%Y-%m-%dT%H}:00:00"),
             T2=_smooth(lat, lon), U10=np.ones_like(lat), V10=np.zeros_like(lat))
    (tmp_path / "roster.json").write_text(json.dumps({"schema": "gpuwm.roster.v1", "rows": [
        {"id": "m1", "engine": "hex"}, {"id": "m2", "engine": "regional", "label": "RRFS start"},
        {"id": "m8", "engine": "reuse", "from": {"cycleLagHours": 6, "row": "m1"}}]}))
    _asos(tmp_path / "asos.csv", lat, lon, ((15, 15), (20, 25)), init)
    members = {"name": "r", "init": f"{init:%Y-%m-%dT%H}", "hours": 0,
               "expand": [{"kind": "roster-run", "path": str(tmp_path / "run"), "roster": str(tmp_path / "roster.json")}]}
    doc = run(members, {}, {"asos": {"csv": [str(tmp_path / "asos.csv")]}, "edgeCells": 2, "stationMaxKm": 6},
              tmp_path / "out", log=lambda s: None)
    assert [m["id"] for m in doc["members"]] == ["m1"]
    assert [m["id"] for m in doc["members_missing"]] == ["m2", "m8"]
    assert doc["members_missing"][0]["label"] == "RRFS start"


def test_the_scorer_answers_its_contract_and_an_unknown_command_is_refused(tmp_path):
    assert native.run("version").strip() == native.CONTRACT
    with pytest.raises(RuntimeError, match="unknown command"):
        native.run("apply", tmp_path / "x")


def test_an_older_rw_verify_without_the_scorer_is_refused_by_name(tmp_path, monkeypatch):
    """An rw_verify from a woof before the scorer passes the request contract check; it is refused before any fetch."""
    old = tmp_path / "rw_verify"
    old.write_text("#!/bin/sh\necho 'rw_verify --request REQUEST.json'\nexit 2\n")
    old.chmod(0o755)
    native._checked.cache_clear()
    with pytest.raises(native.NativeMissing, match="no ensemble scorer"):
        native._checked(str(old))


def test_sounding_sites_come_from_the_table_and_an_unknown_one_is_refused(tmp_path):
    """Any site the table holds is scored (a fixed list of a few sites dropped the rest unseen); one it does not hold
    is refused by name."""
    from woof.verify.ensemble import obs
    init = datetime(2026, 5, 20, 0, tzinfo=obs.timezone.utc)
    raob = tmp_path / "raob.csv"
    raob.write_text("station,validUTC,levelcode,pressure_mb,height_m,tmpc,dwpc,drct,speed_kts,bearing,range_sm\n"
                    "KOUN,2026-05-20 00:00:00,4,500.0,5800.0,-12.5,-20.0,270.0,40,M,M\n"
                    "KGRB,2026-05-20 00:00:00,4,850.0,1500.0,8.0,2.0,180.0,10,M,M\n")
    sites = obs.raob_sites({"KOUN": [35.18, -97.44], "kgrb": [44.48, -88.13]}, tmp_path)
    out, stations = obs.read_raob([raob], [init], sites)
    assert sorted(s["id"] for s in stations) == ["KGRB", "KOUN"]
    assert out["t500"] == [(init, "KOUN", pytest.approx(260.65))]
    with pytest.raises(ValueError, match="KGRB"):
        obs.read_raob([raob], [init], {"KOUN": (35.18, -97.44)})

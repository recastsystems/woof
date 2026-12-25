"""Storm-shaped regions from guidance fields, sized to a cell budget (woof.hex.storm_regions)."""
import json
import math

import numpy as np
import pytest

from woof.hex import mesh_shape
from woof.hex import storm_regions as sr


def guidance(storms=(), hours=24.0, step=0.5):
    """A calm globe on a ``step``-degree grid with each storm painted as an elliptical patch.

    A storm is (lat, lon, semi_major_km, semi_minor_km, azimuth_deg, kind): ``band`` is a rain band over land,
    ``low`` a deep wind storm at sea."""
    lats = np.arange(-89.75, 90.0, step)
    lons = np.arange(-179.75, 180.0, step)
    lat, lon = np.meshgrid(lats, lons, indexing="ij")
    shape = lat.shape
    land = np.zeros(shape)
    fields = dict(precip_mm=np.zeros(shape), wind10_ms=np.full(shape, 6.0), gust_ms=np.full(shape, 9.0),
                  mslp_hpa=np.full(shape, 1013.0),
                  absv850=2 * sr.OMEGA * np.sin(np.radians(lat)), cape=np.zeros(shape))
    for clat, clon, a, b, az, kind in storms:
        x, y = sr._plane_km(clat, clon, lat, lon)
        t = math.radians(az)
        u, v = x * math.sin(t) + y * math.cos(t), x * math.cos(t) - y * math.sin(t)
        r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        inside = r <= 1.0
        if kind == "band":
            land[(np.hypot(x, y) < 1500.0)] = 1.0
            fields["precip_mm"] = np.where(inside, 80.0 * (1.2 - r), fields["precip_mm"])
            fields["cape"] = np.where(inside, 2500.0, fields["cape"])
        else:
            fields["mslp_hpa"] = np.minimum(fields["mslp_hpa"], 1013.0 - 48.0 * np.exp(-r ** 2))
            fields["wind10_ms"] = np.where(inside, 28.0, fields["wind10_ms"])
            fields["gust_ms"] = np.where(inside, 36.0, fields["gust_ms"])
            fields["precip_mm"] = np.where(inside, 30.0, fields["precip_mm"])
    return sr.Guidance(lats=lats, lons=lons, land=land, hours=hours, **fields)


BAND = (38.0, -92.0, 260.0, 90.0, 45.0, "band")
LOW = (52.0, -28.0, 240.0, 200.0, 0.0, "low")


def area_count(spec):
    """A monotone stand-in for the generator: a 60 km background plus each ring's own area at its spacing."""
    cells = 4 * math.pi * sr.EARTH_RADIUS_KM ** 2 / (0.866 * 60.0 ** 2)
    for row in spec["regions"]:
        cells += mesh_shape.area_km2(row["shape"]) / (0.866 * row["spacing_km"] ** 2)
    return int(cells)


def test_both_storms_are_found_where_they_are_with_their_shape():
    storms = sr.find_storms(guidance([BAND, LOW]), max_major_km=320.0, max_minor_km=170.0)
    assert len(storms) == 2
    near = {kind: min(storms, key=lambda s: sr.distance_km(s.lat, s.lon, lat, lon))
            for lat, lon, *_, kind in (BAND, LOW)}
    band, low = near["band"], near["low"]
    assert sr.distance_km(band.lat, band.lon, BAND[0], BAND[1]) < 60.0
    assert sr.distance_km(low.lat, low.lon, LOW[0], LOW[1]) < 60.0
    # The band keeps its own orientation and elongation: its ellipse costs far less than its circle.
    assert abs(band.azimuth_deg - 45.0) < 15.0
    assert band.semi_major_km / band.semi_minor_km > 1.8
    assert band.land_fraction > 0.9 and band.max_precip_mm > 50.0
    assert low.min_mslp_hpa < 970.0
    assert all(s.priority > 0 for s in storms)
    assert storms == sorted(storms, key=lambda s: -s.priority)


def test_a_calm_globe_has_no_storms():
    assert sr.find_storms(guidance()) == []


def test_the_budget_decides_how_many_regions_and_every_one_is_a_ladder():
    storms = sr.find_storms(guidance([BAND, LOW]), max_major_km=320.0, max_minor_km=170.0)
    one = sr.allocate(storms[:1], budget_cells=10 ** 9, background_km=60.0, count=area_count)
    both = sr.allocate(storms, budget_cells=10 ** 9, background_km=60.0, count=area_count)
    budget = (one.cells + both.cells) // 2
    tight = sr.allocate(storms, budget_cells=budget, background_km=60.0, count=area_count)
    assert len(both.storms) == 2 and len(tight.storms) == 1 and tight.cells <= budget
    assert [t["fits"] for t in tight.trials] == [True, False]
    spacings = sorted({row["spacing_km"] for row in both.spec["regions"]})
    assert spacings == [3.0, 6.0, 12.0, 24.0]  # the halving ladder below 0.65 x 60 km
    assert [row["spacing_km"] for row in both.spec["regions"]] == sorted(
        (row["spacing_km"] for row in both.spec["regions"]), reverse=True)
    for row in both.spec["regions"]:
        mesh_shape.check_simple(row["shape"])
    nothing = sr.allocate(storms, budget_cells=1000, background_km=60.0, count=area_count)
    assert nothing.storms == [] and nothing.spec is None


def test_the_finest_spacing_goes_to_the_first_storms_only_and_is_capped_in_size():
    storms = sr.find_storms(guidance([BAND, LOW]), max_major_km=320.0, max_minor_km=170.0)
    result = sr.allocate(storms, budget_cells=10 ** 9, background_km=48.0, spacings_km=(1.5, 3.0),
                         finest_count=1, count=area_count)
    assert [s.spacing_km for s in result.storms] == [1.5, 3.0]
    assert result.storms[0].semi_major_km <= 220.0 and result.storms[0].semi_minor_km <= 125.0
    assert min(row["spacing_km"] for row in result.spec["regions"]) == 1.5
    with pytest.raises(ValueError, match="not finer"):
        sr.ladder_km(40.0, 48.0)


def test_a_storm_is_followed_into_the_next_window():
    moved = (BAND[0], BAND[1] + 100.0 / (111.2 * math.cos(math.radians(BAND[0]))), *BAND[2:])
    storms = sr.find_storms(guidance([BAND]))
    later = sr.follow(storms, guidance([moved], hours=3.0))
    shift = sr.distance_km(storms[0].lat, storms[0].lon, later[0].lat, later[0].lon)
    assert 70.0 < shift < 130.0
    assert later[0].semi_major_km == storms[0].semi_major_km
    # No storm near it: it stays.
    assert sr.follow(storms, guidance(hours=3.0)) == storms


def test_guidance_refuses_a_field_off_its_grid():
    g = guidance()
    with pytest.raises(ValueError, match="cape"):
        sr.Guidance(**{**g.__dict__, "cape": g.cape[:-1]})


def test_the_generator_counts_the_spec():
    try:
        from woof.hex.swath.sizing import resolve_engine
        resolve_engine(None)
    except Exception as error:  # the generator ships in the wheel's libexec; a source tree may lack it
        pytest.skip(f"rw_mpas_mesh not found: {error}")
    storms = [sr.Storm(lat=46.2, lon=8.0, semi_major_km=160.0, semi_minor_km=90.0, azimuth_deg=65.0, spacing_km=3.0)]
    spec = sr.region_spec("alps", storms, background_km=96.0)
    assert 70_000 < sr.generator_cells(spec) < 150_000


def _guidance_file(tmp_path):
    path = tmp_path / "guidance.npz"
    np.savez(path, **sr.guidance_archive(guidance([BAND, LOW])))
    return path


def test_mesh_plan_storms_gives_the_mesh_door_the_spec_of_the_day_s_storms(tmp_path, monkeypatch):
    """The storm finder was reachable only as ``python -m woof.hex.storm_regions`` from a guidance archive built by hand.
    ``mesh-plan --storms`` (and ``zoom --storms``) writes the spec and hands it on as ``--spec``."""
    from woof.hex import mesh_plan_door
    from woof.hex.cli import build_parser
    from woof.hex.swath import sizing

    monkeypatch.setattr(sr, "generator_cells", area_count)
    monkeypatch.setattr(sr, "census_cells", area_count)
    both = sr.allocate(sr.find_storms(guidance([BAND, LOW])), budget_cells=10 ** 9, background_km=96.0,
                       count=area_count)
    priced = {}

    def dry_run(spec, **words):
        priced["spec"] = spec
        raise RuntimeError("priced")

    monkeypatch.setattr(sizing, "dry_run", dry_run)
    arguments = build_parser().parse_args([
        "mesh-plan", "--storms", "--storm-guidance", str(_guidance_file(tmp_path)), "--storm-cells",
        str(both.cells), "--background-km", "96"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="priced"):
        arguments.handler(arguments)
    written = tmp_path / "storm-regions" / "storm-regions-spec.json"
    assert arguments.spec == written and priced["spec"] == json.loads(written.read_text())
    assert priced["spec"] == both.spec and len(both.storms) == 2
    receipt = json.loads((tmp_path / "storm-regions" / "storm-regions.json").read_text())
    assert receipt["cells"] == both.cells and len(receipt["storms"]) == 2

    ran = {}
    monkeypatch.setattr(mesh_plan_door, "run_global_mesh", lambda a: ran.update(vars(a)) or 0)
    zoom = build_parser().parse_args([
        "zoom", "--storms", "--storm-guidance", str(_guidance_file(tmp_path)), "--storm-cells", str(both.cells),
        "--work-dir", str(tmp_path / "run")])
    assert zoom.handler(zoom) == 0
    assert ran["spec"] == tmp_path / "run" / "storm-regions" / "storm-regions-spec.json"
    assert ran["global_mesh"] and ran["generate"] and ran["run"]
    with pytest.raises(Exception, match="draws the fine areas itself"):
        clash = build_parser().parse_args(["zoom", "--storms", "--point", "30,-90", "--work-dir", str(tmp_path / "x")])
        clash.handler(clash)


def test_the_gfs_guidance_is_read_by_the_index_and_kept_at_its_extremes(tmp_path, monkeypatch):
    """Each file's records are cut by their .idx byte ranges (rain from the run's own 0 to 24 h total, not the last
    bucket, and the surface CAPE, not a layer's) and the window keeps each field's extreme."""
    from woof.hex.hillclimb import bench_common, bench_fields, bench_truth

    names = ["PRMSL:mean sea level", "ABSV:850 mb", "APCP:surface:bucket", "APCP:surface:0-1 day acc fcst",
             "CAPE:surface", "CAPE:180-0 mb above ground", "UGRD:10 m above ground", "VGRD:10 m above ground",
             "GUST:surface", "LAND:surface", "TMP:2 m above ground"]

    def idx(lead):
        lines = []
        for i, name in enumerate(names):
            var, level, *when = name.split(":")
            if when and when[0] == "0-1 day acc fcst" and lead != 24:
                continue
            when = when[0] if when and when[0] != "bucket" else (f"{lead - 3}-{lead} hour acc fcst" if when else
                                                                  f"{lead} hour fcst")
            lines.append(f"{len(lines) + 1}:{1000 * lead + 10 * i}:d=2024100912:{var}:{level}:{when}:")
        return "\n".join(lines) + "\n"

    value = {"PRMSL": lambda lead: 100000.0 + 100.0 * lead, "ABSV": lambda lead: -1e-4 * lead,
             "APCP:surface:bucket": lambda lead: 999.0, "APCP:surface:0-1 day acc fcst": lambda lead: 42.0,
             "CAPE": lambda lead: 100.0 * lead, "CAPE:180-0 mb above ground": lambda lead: 9999.0,
             "UGRD": lambda lead: float(lead), "VGRD": lambda lead: 0.0, "GUST": lambda lead: 30.0 - lead,
             "LAND": lambda lead: 1.0, "TMP": lambda lead: 300.0}

    def record(offset):
        lead, i = divmod(offset, 1000)
        name = names[i // 10]
        return lead, (value[name] if name in value else value[name.split(":")[0]])(lead)

    def http_get(url, out, *, byte_range):
        out.write_bytes(f"<{byte_range[0]}>".encode())
        return out

    def grib_decode(dump, inventory, path, scratch):
        offsets = [int(part) for part in path.read_text().strip("<>").split("><")]
        return [({}, np.full((3, 4), record(offset)[1])) for offset in offsets]

    monkeypatch.setattr(bench_truth, "bridges", lambda: {"dump": "dump", "inventory": "inventory"})
    monkeypatch.setattr(bench_common, "http_text", lambda url: idx(int(url.split(".f")[-1][:3])))
    monkeypatch.setattr(bench_common, "http_get", http_get)
    monkeypatch.setattr(bench_fields, "grib_decode", grib_decode)
    got = sr.gfs_guidance("2024-10-09T12", tmp_path, log=lambda line: None)
    assert got.lats.tolist() == [-90.0, 0.0, 90.0] and got.lons.tolist() == [0.0, 90.0, 180.0, 270.0]
    assert (got.wind10_ms == 24.0).all() and (got.gust_ms == 27.0).all() and (got.cape == 2400.0).all()
    assert (got.mslp_hpa == 1003.0).all() and np.allclose(got.absv850, 24e-4) and (got.land == 1.0).all()
    assert (got.precip_mm == 42.0).all() and got.hours == 24.0
    assert not list(tmp_path.glob("gfs.f*"))


def test_trials_take_the_planner_s_count_and_the_generator_confirms_the_spec_once(monkeypatch):
    """Every storm tried is priced by the planner's integral; the generator, which took over 20 minutes for one count
    at a million cells, is asked only for the spec chosen.  Should it count more than the budget, the last storm
    comes out and the rest is confirmed again."""
    storms = sr.find_storms(guidance([BAND, LOW]), max_major_km=320.0, max_minor_km=170.0)
    planner, generator = [], []

    def plan(spec):
        planner.append(len(spec["regions"]))
        return area_count(spec)

    def confirm(spec):
        generator.append(len(spec["regions"]))
        return area_count(spec)

    both = sr.allocate(storms, budget_cells=10 ** 9, background_km=60.0, count=plan, confirm=confirm)
    assert len(both.storms) == 2 and len(planner) == 2 and len(generator) == 1
    assert both.cells == area_count(both.spec) and both.trials[-1]["confirmed_regions"] == 2

    one = sr.allocate(storms[:1], budget_cells=10 ** 9, background_km=60.0, count=area_count)
    budget = (one.cells + both.cells) // 2
    # The planner fits both storms in the budget; the generator counts more, so the second comes out.
    over = sr.allocate(storms, budget_cells=budget, background_km=60.0, count=lambda spec: 0,
                       confirm=area_count)
    assert len(over.storms) == 1 and over.cells == one.cells <= budget
    assert [t["fits"] for t in over.trials] == [True, True, False, True]


def test_the_planner_s_count_is_the_census_of_geometry_2():
    storms = [sr.Storm(lat=46.2, lon=8.0, semi_major_km=160.0, semi_minor_km=90.0, azimuth_deg=65.0, spacing_km=3.0)]
    spec = sr.region_spec("alps", storms, background_km=96.0)
    # The same window test_the_generator_counts_the_spec holds the generator's own count to.
    assert 70_000 < sr.census_cells(spec) < 150_000

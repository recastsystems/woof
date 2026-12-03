"""Storm-shaped regions from guidance fields, sized to a cell budget (woof.hex.storm_regions)."""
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

"""A GFS or ECMWF start takes HRRR's low-level water vapour where HRRR covers the domain (woof/ingest/start_air.py).

Breakage these hold: a start over the US kept its driving model's own near-ground vapour, 1.7 to 2.0 F of dew point too
moist at the Pensacola stations on 19 Dec 2026, after the soil had already been taken from HRRR (item 33).
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import constants as c
from woof.ingest import start_air
from woof.static.lambert import LambertGrid

_real_strict = start_air._strict

NZ, NY, NX = 30, 36, 44
#: HRRR's own projection, on a coarse 30 km lattice so the test is light.
PROJECTION = dict(lat1=21.138123, lon1=237.280472, lov=262.5, latin1=38.5, latin2=38.5,
                  dlon=30000.0, dlat=30000.0, nx=180, ny=106)
LEVELS_PA = np.arange(100000.0, 37500.0, -2500.0)


@dataclasses.dataclass(frozen=True)
class FakeResult:
    state: object
    total_pressure: np.ndarray
    surface_pressure: np.ndarray
    surface_qv: np.ndarray


def _grid(center_lat=34.0, center_lon=-90.0):
    grid = LambertGrid(ref_lat=center_lat, ref_lon=center_lon, truelat1=38.5, truelat2=38.5, stand_lon=-97.5,
                       dx=3000.0, dy=3000.0, e_we=NX + 1, e_sn=NY + 1)
    return grid


def _result(surface_pa=101000.0, qv=0.016):
    """A hydrostatic-looking column: pressure falling 30 hPa a level from the surface, theta 300 K."""
    p = surface_pa - 3000.0 * (np.arange(NZ, dtype=np.float64) + 0.5)
    total_pressure = np.broadcast_to(p[:, None, None], (NZ, NY, NX)).copy()
    phb = np.cumsum(np.full(NZ + 1, 250.0 * c.G)) - 250.0 * c.G
    state = SimpleNamespace(
        qv=np.full((NZ, NY, NX), qv, dtype=np.float32),
        thp=np.zeros((NZ, NY, NX), dtype=np.float32),
        thb=np.full(NZ, 300.0, dtype=np.float32),
        php=np.zeros((NZ + 1, NY, NX), dtype=np.float32),
        phb=np.broadcast_to(phb[:, None, None], (NZ + 1, NY, NX)).astype(np.float32).copy(),
        use_theta_m=0)
    return FakeResult(state=state, total_pressure=total_pressure,
                      surface_pressure=np.full((NY, NX), surface_pa), surface_qv=np.full((NY, NX), qv))


def _donor(q_levels=0.010, q2=0.011, psfc=99000.0):
    shape = (PROJECTION["ny"], PROJECTION["nx"])
    humidity = np.full((LEVELS_PA.size,) + shape, q_levels)
    return humidity, LEVELS_PA.copy(), np.full(shape, q2), np.full(shape, psfc), dict(PROJECTION)


def _run(result, *, grid=None, source="gfs", donor=None, calls=None, **kwargs):
    donor = donor or _donor()

    def fetch(row, cycle, root):
        if calls is not None:
            calls.append(cycle)
        return root / "air.grib2"

    return start_air.correct_start_air(
        result, grid=grid or _grid(), valid_time=__import__("datetime").datetime(2026, 12, 19, 6),
        source=source, spec_bdy_width=5, cache_dir="/nonexistent", fetch=fetch,
        decode=lambda row, path: donor, **kwargs)


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    # The battery runs strict numerics by default; the correction is a fast-numerics default.
    monkeypatch.setattr(start_air, "_strict", lambda: False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setenv("WOOF_START_AIR", "on")


def test_a_gfs_start_takes_hrrrs_low_level_vapour_inside_and_keeps_its_edges_and_upper_air():
    result = _result()
    before = result.state.qv.copy()
    out, receipt = _run(result)
    qv = out.state.qv
    j, i = NY // 2, NX // 2
    # The lowest level (995 hPa, under the donor's 990 hPa ground) takes its 2 m value: r = q / (1 - q).
    assert qv[0, j, i] == pytest.approx(0.011 / (1 - 0.011), rel=1e-5)
    # Within 150 hPa of the ground the donor's levels hold (0.010 specific humidity above its ground).
    assert qv[3, j, i] == pytest.approx(0.010 / (1 - 0.010), rel=1e-4)
    # Above 300 hPa from the ground the start's own vapour stays, byte for byte.
    deep = (result.surface_pressure[j, i] - result.total_pressure[:, j, i]) / 100.0 >= 300.0
    assert deep.any() and np.array_equal(qv[deep], before[deep])
    # The relaxation rows (5) keep the source's vapour, where the boundaries act.
    assert np.array_equal(qv[:, :5, :], before[:, :5, :])
    assert np.array_equal(qv[:, :, -5:], before[:, :, -5:])
    assert out.surface_qv[j, i] == pytest.approx(0.011 / (1 - 0.011), rel=1e-6)
    assert receipt["donor"] == "hrrr-f00-air"
    assert receipt["q2_mean_g_per_kg_after"] < receipt["q2_mean_g_per_kg_before"]


def test_a_drier_column_is_thinner_at_held_pressure():
    result = _result()
    out, _ = _run(result)
    j, i = NY // 2, NX // 2
    php = out.state.php[:, j, i].astype(np.float64)
    qv_new = out.state.qv[:, j, i].astype(np.float64)
    ratio = (1.0 + c.RVOVRD * qv_new) / (1.0 + c.RVOVRD * 0.016)
    thickness = np.diff(out.state.phb[:, j, i].astype(np.float64))
    assert php[0] == 0.0
    assert np.allclose(php[1:], np.cumsum(thickness * (ratio - 1.0)), rtol=1e-4, atol=1e-3)
    assert php[-1] < 0.0


def test_vapour_is_held_at_saturation():
    result = _result()
    out, _ = _run(result, donor=_donor(q_levels=0.05, q2=0.05))
    t = 300.0 * (result.total_pressure / 1.0e5) ** (c.RD / c.CP)
    qsat = start_air.saturation_mixing_ratio(t, result.total_pressure)
    j, i = NY // 2, NX // 2
    assert np.all(out.state.qv[:8, j, i] <= np.maximum(qsat[:8, j, i], 0.016) * (1 + 1e-6))


def test_strict_numerics_the_donors_own_model_and_the_switch_leave_the_start_alone(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(start_air, "_strict", _real_strict)
    for mode, source, env in (("strict", "gfs", None), ("fast", "gfs", ("GPUWM_WRF_EXACT", "1")),
                              ("fast", "hrrr-native", None), ("fast", "rrfs", None),
                              ("fast", "ifs", ("WOOF_START_AIR", "off")), ("fast", "gfs", ("WOOF_START_AIR", ""))):
        monkeypatch.setattr(numerics, "peek", lambda mode=mode: mode)
        if env:
            monkeypatch.setenv(*env)
        result = _result()
        before = result.state.qv.copy()
        calls = []
        out, receipt = _run(result, source=source, calls=calls)
        assert np.array_equal(out.state.qv, before) and calls == []
        assert receipt["donor"].startswith("none")
        if env:
            monkeypatch.setenv("WOOF_START_AIR", "on") if env[0] == "WOOF_START_AIR" else monkeypatch.delenv(env[0])


def test_a_grid_without_geography_keeps_the_sources_vapour_and_says_so(capsys):
    result = _result()
    before = result.state.qv.copy()
    calls = []
    out, receipt = _run(result, grid=SimpleNamespace(), calls=calls)
    assert np.array_equal(out.state.qv, before) and calls == []
    assert "latitudes cannot be read" in capsys.readouterr().err
    assert receipt["donor"].startswith("none")


def test_a_domain_outside_hrrrs_grid_fetches_nothing():
    calls = []
    result = _result()
    before = result.state.qv.copy()
    out, receipt = _run(result, grid=_grid(48.2, 16.4), calls=calls)
    assert calls == [] and np.array_equal(out.state.qv, before)
    assert "outside" in receipt["donor"]


def test_an_unreachable_donor_keeps_the_sources_vapour_and_says_so(capsys):
    result = _result()
    before = result.state.qv.copy()

    def fetch(row, cycle, root):
        raise OSError("HTTP 404")

    out, receipt = start_air.correct_start_air(
        result, grid=_grid(), valid_time=__import__("datetime").datetime(2026, 12, 19, 6), source="ifs",
        spec_bdy_width=5, fetch=fetch, decode=None)
    assert np.array_equal(out.state.qv, before)
    assert "HTTP 404" in receipt["donor"] and "unavailable" in capsys.readouterr().err


def test_donor_levels_under_its_own_ground_are_not_read():
    # Donor ground at 850 hPa: its 1000 to 875 hPa levels are extrapolation and must not be read.
    humidity = np.where(LEVELS_PA[:, None, None] > 85000.0, 0.030, 0.004) * np.ones((1, 2, 2))
    q2 = np.full((2, 2), 0.006)
    psfc = np.full((2, 2), 85000.0)
    target = np.array([90000.0, 85000.0, 84000.0, 80000.0])[:, None, None] * np.ones((1, 2, 2))
    r = start_air.donor_mixing_ratio(target, humidity, LEVELS_PA, q2, psfc)
    assert r[0, 0, 0] == pytest.approx(0.006 / 0.994)          # under the donor's ground: its 2 m value
    assert r[1, 0, 0] == pytest.approx(0.006 / 0.994)
    assert 0.004 / 0.996 < r[2, 0, 0] < 0.006 / 0.994           # between its 2 m and 825 hPa
    assert r[3, 0, 0] == pytest.approx(0.004 / 0.996)


def test_the_table_row_is_complete():
    doc = start_air.load_rows()
    row = doc["donors"][0]
    assert row["id"] == "hrrr-f00-air" and row["depth_hpa"] == [150, 300]
    assert {("SPFH", "2 m above ground"), ("PRES", "surface"), ("SPFH", "1000 mb"), ("SPFH", "400 mb")} <= {
        (r["variable"], r["level"]) for r in row["records"]}


def test_every_start_route_calls_the_correction():
    from pathlib import Path
    import woof
    root = Path(woof.__file__).parent
    for route in ("gfs_direct.py", "mapped_direct.py"):
        assert "correct_route_start(" in (root / route).read_text(encoding="utf-8"), route


def test_a_plain_start_is_the_sources_own_and_says_nothing(monkeypatch, capsys):
    """Experimental in 3.0.20: with nothing set a GFS or ECMWF start keeps its own vapour, fetches nothing, and prints
    nothing; WOOF_START_AIR=on asks for HRRR's."""
    monkeypatch.delenv("WOOF_START_AIR", raising=False)
    for source in ("gfs", "ifs"):
        result = _result()
        before = result.state.qv.copy()
        calls = []
        out, receipt = _run(result, source=source, calls=calls)
        assert np.array_equal(out.state.qv, before) and calls == []
        assert "WOOF_START_AIR=on" in receipt["donor"]
    assert capsys.readouterr().err == ""


def test_asked_for_on_a_date_before_hrrrs_archive_it_says_so_in_one_line(capsys):
    """Asked for, on a start HRRR's archive does not hold, the run says it went on with the source's own vapour."""
    result = _result()
    before = result.state.qv.copy()
    rows = start_air.load_rows()
    rows = {**rows, "donors": [{**rows["donors"][0], "valid_from": "2030-01-01T00:00:00Z"}]}
    out, receipt = _run(result, rows=rows)
    assert np.array_equal(out.state.qv, before)
    said = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert len(said) == 1 and "before the donor archive" in said[0]

"""The relative humidity a start's init reads gives the source's own water vapour (woof.hex.start_vapour)."""
import json
import subprocess

import numpy as np
import pytest

from woof.hex import hrrr_intermediate as hi
from woof.hex import init_sources as isrc
from woof.hex import numerics, start_vapour
from woof.hex.wps_intermediate import WpsIntermediateReader

TARGET = hi.LatLonTarget(south=-90.0, west=0.0, dlat=45.0, dlon=90.0, nx=4, ny=5)
RELATIVE = np.linspace(5.0, 100.0, 20).reshape(5, 4)
# (level Pa, temperature K): warm moist air near the ground, the part-ice band, and all ice.
COLUMN = ((100000, 303.15), (85000, 288.15), (70000, 272.0), (60000, 263.15), (50000, 252.0), (30000, 230.0), (20000, 215.0))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def _record(name, level, values, units="-"):
    return hi.wps_record_bytes(hdate="2026-12-10_00:00:00", xfcst=0.0, map_source="source", field_name=name, units=units,
                               description="vapour fixture", level=float(level), target=TARGET,
                               values=np.asarray(values, dtype=np.float32))


def _ncep_vapour(t):
    """Saturation as NCEP tabulates it for the RH it publishes (fpvsnew), written out for one temperature."""
    def over(latent, specific_heat):
        a = -(1846.0 - specific_heat) / 461.5
        b = a + latent / (461.5 * 273.16)
        return 610.78 * (273.16 / t) ** a * np.exp(b * (1 - 273.16 / t))
    water, ice = over(2.5e6, 4185.5), over(2.83358e6, 2106.0)
    share = min(max((t - 253.16) / 20.0, 0.0), 1.0)
    return share * water + (1 - share) * ice


def _published(map_source, p, t, q):
    """The RH (%) the centre publishes for specific humidity q."""
    vapour_pressure = q * p / (0.621981 + 0.378019 * q)
    if map_source == "ncep-gfs":
        es = _ncep_vapour(t)
        return 100 * q / (0.62199 * es / (p - 0.37801 * es))
    if map_source == "ecmwf":
        share = min(max((t - 250.16) / 23.0, 0.0), 1.0) ** 2
        return 100 * vapour_pressure / (share * 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))
                                        + (1 - share) * 611.21 * np.exp(22.587 * (t - 273.16) / (t + 0.7)))
    return 100 * vapour_pressure / (610.78 * np.exp(17.269 * (t - 273.16) / (t - 35.86)))


def _wps(t, rh):
    """WPS's fix_gfs_rh, as the reader applies it to NCEP's and ECMWF's RH."""
    if t > 273.15:
        return rh
    ice = 0.01 * np.exp(9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t)
    water = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 273.15 + 243.5))
    share = min((273.15 - t) / 20.0, 1.0)
    return rh * (share * ice + (1 - share) * water) / water


def _q(p, t):
    return RELATIVE / 100 * 0.62199 * _ncep_vapour(t) / (p - 0.37801 * _ncep_vapour(t))


def _met_bytes(map_source, *, with_q):
    records = []
    for p, t in COLUMN:
        rh = _published(map_source, p, t, _q(p, t))
        records += [_record("TT", p, np.full((5, 4), t), "K"),
                    _record("RH", p, rh if map_source == "dwd" else _wps(t, rh), "%")]
        if with_q:
            records.append(_record("SPECHUMD", p, _q(p, t), "kg kg-1"))
    records.append(_record("RH", 200100, np.full((5, 4), 77.0), "%"))
    return b"".join(records)


def _decode(monkeypatch, tmp_path, source, met_bytes):
    """init_sources.decode with a reader that writes ``met_bytes``; the row, the receipt and the fields read back."""
    row = isrc.resolve_source(isrc.load_table(), source)

    def reader(argv, **_):
        out = argv[argv.index("--out") + 1]
        with open(out, "wb") as handle:
            handle.write(met_bytes)
        rules = [{"rule": "rh_over_ice_to_liquid", "applied": row["decode"]["map_source"] != "dwd"}]
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"rules": rules}), stderr="")

    monkeypatch.setattr(isrc.subprocess, "run", reader)
    writer = tmp_path / "met_intermediate"
    writer.write_bytes(b"")
    receipt = isrc.decode(row, ["file.grib2"], isrc.Cycle.parse("2026-12-10T00"), tmp_path, writer)
    with WpsIntermediateReader(receipt["met"]) as opened:
        fields = {(f.field, f.level): np.asarray(f.values, dtype=np.float64) for f in opened.iter_fields()}
    return row, receipt, fields


def _init_mixing_ratio(p, t, rh):
    """MPAS's init (mpas_init_atm_cases.F): qv = 0.01 rslf(p, T) RH, with its polynomial over water."""
    x = max(-80.0, t - 273.16)
    es = np.polyval([-.321582393e-13, .379534310e-11, .702620698e-8, .203154182e-5, .299291081e-3, .264224321e-1,
                     .143177157e1, .444606896e2, .611583699e3], x)
    return 0.01 * rh * 0.622 * es / (p - es)


@pytest.mark.parametrize("source, map_source, with_q", [
    ("gfs", "ncep-gfs", False), ("gefs", "ncep-gfs", False), ("ifs", "ecmwf", True), ("ifs", "ecmwf", False),
    ("era5-cds", "ecmwf", True), ("icon", "dwd", False)])
def test_the_init_makes_the_sources_own_vapour(monkeypatch, tmp_path, source, map_source, with_q):
    row, receipt, fields = _decode(monkeypatch, tmp_path, source, _met_bytes(map_source, with_q=with_q))
    assert row["first_guess"]["use_spechumd"] == "no"
    for p, t in COLUMN:
        q = _q(p, t).T
        made = _init_mixing_ratio(p, t, fields["RH", float(p)])
        # 2e-4: the published curves' constants to the digits written above. Before, 3 to 4 % off at 30 C.
        np.testing.assert_allclose(made / (q / (1 - q)), 1.0, atol=2e-4, err_msg=f"{source} {p} Pa {t} K")
    assert receipt["vapour"]["levels_from"] == {"specific humidity" if with_q else "relative humidity": len(COLUMN)}
    np.testing.assert_array_equal(fields["RH", 200100.0], 77.0)


def test_strict_keeps_the_readers_file(monkeypatch, tmp_path):
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    written = _met_bytes("ecmwf", with_q=True)
    _, receipt, _ = _decode(monkeypatch, tmp_path, "ifs", written)
    assert open(receipt["met"], "rb").read() == written and receipt["vapour"]["applied"] is False


def test_points_without_a_value_and_levels_above_the_curve_stay(tmp_path):
    rh = np.full((5, 4), 40.0, dtype=np.float32)
    rh[0, 0] = -1.0e30
    met = tmp_path / "MET"
    met.write_bytes(_record("TT", 50000, np.full((5, 4), 250.0)) + _record("RH", 50000, rh)
                    + _record("TT", 100, np.full((5, 4), 265.0)) + _record("RH", 100, rh))  # 1 hPa: es is over the pressure
    start_vapour.rewrite(met, "ncep-gfs", over_ice_undone=False)
    with WpsIntermediateReader(met) as opened:
        found = {f.level: f.values for f in opened.iter_fields(include={"RH"})}
    assert found[50000.0].T[0, 0] == np.float32(-1.0e30) and (found[50000.0].T.flat[1:] < 40.0).all()
    np.testing.assert_array_equal(found[100.0].T, rh)


def test_a_donors_levels_are_read_as_gfs_publishes_them(tmp_path):
    """GFS's 20 hPa RH, put above ICON's top as published (over ice), was read as RH over water: 1.8 times its vapour at -60 C."""
    t, p, q = 213.0, 2000, np.full((5, 4), 3.0e-6)
    met = tmp_path / "MET"
    met.write_bytes(_record("TT", p, np.full((5, 4), t)) + _record("RH", p, _published("ncep-gfs", p, t, q))
                    + _record("TT", 5000, np.full((5, 4), t)) + _record("RH", 5000, np.full((5, 4), 3.0)))
    row = isrc.resolve_source(isrc.load_table(), "icon")
    donor = {"blended_levels": [{"level_pa": 3000.0, "donor_weight": 1.0}], "appended_levels_pa": [2000.0]}
    assert start_vapour.from_donor(row, met, donor)["levels_from"] == {"relative humidity": 1}
    with WpsIntermediateReader(met) as opened:
        found = {f.level: f.values for f in opened.iter_fields(include={"RH"})}
    np.testing.assert_allclose(_init_mixing_ratio(p, t, found[2000.0]), 3.0e-6, rtol=3e-4)
    np.testing.assert_array_equal(found[5000.0], 3.0)


def test_a_level_blended_with_the_donor_holds_the_two_sources_own_vapour(monkeypatch, tmp_path):
    """ICON-D2's 250 hPa level is 45 % GFS's: GFS's RH there is over ice, and read over water it gave a quarter too much."""
    from woof.ingest import upper_air_donor
    p, w, own_t, gfs_t = 25000, 0.45, np.full((5, 4), 222.0), np.full((5, 4), 220.0)
    own_q, gfs_q = np.linspace(2.0e-5, 5.0e-5, 20).reshape(5, 4), np.linspace(6.0e-5, 3.0e-5, 20).reshape(5, 4)
    own_rh = 100.0 * own_q / start_vapour.rslf(p, own_t)       # as from_source leaves the source's own level
    gfs_rh = _published("ncep-gfs", p, 220.0, gfs_q / (1.0 + gfs_q))
    met = tmp_path / "MET"
    met.write_bytes(_record("TT", p, own_t) + _record("RH", p, own_rh) + _record("TT", 85000, own_t) + _record("RH", 85000, own_rh))

    def append(path, donor, **_):
        blend = lambda a, b: (1.0 - w) * a + w * b
        met.write_bytes(_record("TT", p, blend(own_t, gfs_t)) + _record("RH", p, blend(own_rh, gfs_rh))
                        + _record("TT", 85000, own_t) + _record("RH", 85000, own_rh)
                        + _record("TT", 2000, gfs_t) + _record("RH", 2000, gfs_rh))
        return {"blended_levels": [{"level_pa": 25000.0, "donor_weight": w}], "appended_levels_pa": [2000.0]}

    monkeypatch.setattr(upper_air_donor, "append_upper_air_to_wps", append)
    row = next(r for r in isrc.load_table()["sources"] if r["id"] == "icon-d2")
    cycle = isrc.Cycle.parse("2026-12-10T00")
    receipt = isrc.upper_air(row, met, cycle, cycle, tmp_path)
    assert receipt["vapour"]["blended_levels"] == 1
    with WpsIntermediateReader(met) as opened:
        found = {(f.field, f.level): f.values for f in opened.iter_fields(include={"RH", "TT"})}
    got = found["RH", 25000.0].T / 100.0 * start_vapour.rslf(p, found["TT", 25000.0].T)
    np.testing.assert_allclose(got, (1.0 - w) * own_q + w * gfs_q, rtol=5e-4)
    np.testing.assert_array_equal(found["RH", 85000.0].T, own_rh.astype(np.float32))


def test_a_level_above_the_sources_humidity_keeps_the_last_levels_vapour(monkeypatch, tmp_path):
    """AIFS has t, u, v and gh at 10 hPa and q only up to 50 hPa: the init read no water at 31 km."""
    q = np.linspace(2.0e-6, 3.0e-6, 20).reshape(5, 4)
    written = b"".join([_record("TT", 5000, np.full((5, 4), 210.0), "K"), _record("SPECHUMD", 5000, q, "kg kg-1"),
                        _record("TT", 10000, np.full((5, 4), 205.0), "K"), _record("SPECHUMD", 10000, 2 * q, "kg kg-1"),
                        _record("TT", 1000, np.full((5, 4), 225.0), "K")])
    _, receipt, fields = _decode(monkeypatch, tmp_path, "aifs", written)
    assert receipt["vapour"]["to_pa"] == [1000.0] and len(fields) == 6
    np.testing.assert_array_equal(fields["SPECHUMD", 1000.0], q.T.astype(np.float32))
    np.testing.assert_array_equal(fields["SPECHUMD", 10000.0], (2 * q).T.astype(np.float32))
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    _, receipt, fields = _decode(monkeypatch, tmp_path, "aifs", written)
    assert "vapour" not in receipt and ("SPECHUMD", 1000.0) not in fields

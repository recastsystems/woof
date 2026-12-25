"""``woof export-awips``: the door's request, its refusals, and one whole export through the real binary."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from woof import awips_export, rustwx

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "tools" / "rustwx" / "crates" / "rw-awips" / "src"


def parse(*argv):
    parser = argparse.ArgumentParser()
    awips_export.register_cli(parser.add_subparsers(dest="command"))
    return parser.parse_args(["export-awips", *argv])


def test_the_default_request_is_s_band_on_the_mrms_heights(tmp_path):
    request = awips_export.build_request(parse("run", "--out", str(tmp_path / "o")))
    assert request["band"] == "S" and request["operator"] == "auto" and request["reflectivity"] == "model"
    assert request["formats"] == ["grib2", "netcdf"] and request["fields"] == []
    levels = request["levels"]
    assert len(levels["msl_m"]) == 33 and levels["msl_m"][0] == 500 and levels["msl_m"][-1] == 19000
    assert levels["agl_m"] == [1000, 4000] and levels["isotherm_c"] == [0, -10, -20] and levels["native"] is False
    assert request["localization"] is True and request["append"] is False


def test_level_options_take_lists_none_and_the_mrms_set(tmp_path):
    out = str(tmp_path / "o")
    request = awips_export.build_request(parse(
        "a", "--out", out, "--heights-msl", "1500,3000", "--heights-agl", "none", "--isotherms=-10,-20",
        "--native-levels"))
    assert request["levels"] == {"msl_m": [1500, 3000], "agl_m": [], "isotherm_c": [-10, -20], "native": True}
    assert len(awips_export.build_request(parse("a", "--out", out, "--heights-msl", "mrms"))["levels"]["msl_m"]) == 33
    with pytest.raises(ValueError, match="--heights-agl"):
        awips_export.build_request(parse("a", "--out", out, "--heights-agl", "1km"))


def test_the_scheme_of_an_undeclared_history_takes_a_number_or_a_hex_name(tmp_path):
    out = str(tmp_path / "o")
    named = lambda *argv: awips_export.build_request(parse("a", "--out", out, *argv))["microphysics"]
    assert named() is None
    assert named("--microphysics", "28") == named("--microphysics", "mp_thompson_aerosols") == 28
    assert named("--microphysics", "MP_TEMPO") == 900
    with pytest.raises(ValueError, match="mp_wsm6"):
        named("--microphysics", "thompson")


@pytest.mark.parametrize("argv, word", [
    (("run",), "--out"), (("--out", "o"), "history input"), (("run", "--out", "o", "--domains", "1"), "d01"),
    (("run", "--out", "o", "--threads", "0"), "--threads"),
])
def test_a_request_that_cannot_run_is_refused_before_the_binary(argv, word, monkeypatch, capsys):
    monkeypatch.setattr(awips_export, "require_binary", lambda: pytest.fail("the binary was asked for"))
    assert awips_export.main(parse(*argv)) == 2
    assert word in capsys.readouterr().err


def test_the_door_and_the_crate_name_one_contract():
    """The marker, schema and heights are written twice; a drift would refuse every installed binary."""
    source = (CRATE / "lib.rs").read_text(encoding="utf-8")
    literal = re.search(r'pub const ABI: &str = "(.*?)";', source, re.S).group(1)
    assert re.sub(r"\\\n\s*", "", literal) == awips_export.ABI
    assert f'REQUEST_SCHEMA: &str = "{awips_export.REQUEST_SCHEMA}"' in source
    heights = re.search(r"MRMS_HEIGHTS_M: \[f64; 33\] = \[(.*?)\];", (CRATE / "request.rs").read_text(encoding="utf-8"),
                        re.S).group(1)
    assert tuple(int(float(v)) for v in heights.replace("\n", " ").split(",") if v.strip()) == awips_export.MRMS_HEIGHTS_M


def test_the_crate_knows_every_scheme_the_hail_diagnostic_fills():
    """hail.PSD_ROWS gains a scheme; without it here its filled planes would be refused as unfilled."""
    from woof.core.hail import MOMENT_ROWS, PSD_ROWS

    source = (CRATE / "hail.rs").read_text(encoding="utf-8")
    listed = {int(v) for v in re.search(r"PSD_SCHEMES: &\[i32\] = &\[(.*?)\];", source).group(1).split(",")}
    assert set(PSD_ROWS) | {56} <= listed
    assert not listed & {50, 51, 52, 53}, "WRF's own P3 files hold unfilled zeros there; the crate sizes P3's ice itself"
    assert set(MOMENT_ROWS) - listed == {50, 51, 52, 53}


def test_a_binary_older_than_the_export_is_refused_by_name(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(rustwx, "require_simulated_radar_binary", lambda: tmp_path / "rw_simradar")
    monkeypatch.setattr(awips_export.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="usage"))
    assert awips_export.main(parse("run", "--out", str(tmp_path / "o"))) == 2
    assert "radar-display export contract" in capsys.readouterr().err


# --- the real binary ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def binary():
    from woof import bridges

    name = bridges.executable_name("rw_simradar")
    override = os.environ.get(rustwx.SIMULATED_RADAR_ENV)
    found = [Path(override)] if override else []
    found += [rustwx.crate_dir() / "target" / "release" / name]
    for path in found:
        if path.is_file():
            return path
    pytest.skip("rw_simradar is not built")


def write_history(path, *, scheme, fields, valid="2024-05-06_19:00:00"):
    nc = pytest.importorskip("netCDF4")
    pyproj = pytest.importorskip("pyproj")
    nx, ny, nz = 14, 12, 24
    k = np.arange(nz) + 0.5
    t = np.maximum(298 - 3.9 * k, 215)
    p = 97000 * np.exp(-600 * k / 8000)
    grid = pyproj.Proj("+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6370000")
    x, y = np.meshgrid(3000.0 * np.arange(nx) - 20000, 3000.0 * np.arange(ny) - 300000)
    lon, lat = grid(x, y, inverse=True)
    storm = np.zeros((ny, nx), bool)
    storm[4:8, 5:9] = True
    with nc.Dataset(path, "w", format="NETCDF4_CLASSIC") as f:
        for name, size in (("Time", None), ("DateStrLen", 19), ("bottom_top", nz), ("bottom_top_stag", nz + 1),
                           ("south_north", ny), ("west_east", nx)):
            f.createDimension(name, size)
        f.setncatts({"SIMULATION_START_DATE": "2024-05-06_18:00:00", "MAP_PROJ": np.int32(1), "GRID_ID": np.int32(1),
                     "MP_PHYSICS": np.int32(scheme), "TRUELAT1": np.float32(38.5), "TRUELAT2": np.float32(38.5),
                     "STAND_LON": np.float32(-97.5), "DX": np.float32(3000), "DY": np.float32(3000)})
        f.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = nc.stringtochar(np.array([valid], "S19"))[0]

        def put(name, values, vertical=()):
            f.createVariable(name, "f4", ("Time", *vertical, "south_north", "west_east"))[0] = values

        column = lambda v: np.broadcast_to(np.asarray(v)[:, None, None], (len(v), ny, nx))
        mass = ("bottom_top",)
        put("P", np.zeros((nz, ny, nx)), mass)
        put("PB", column(p), mass)
        put("T", column(t * (1e5 / p) ** (287.15 / 1005) - 300), mass)
        put("PH", np.zeros((nz + 1, ny, nx)), ("bottom_top_stag",))
        put("PHB", column(9.81 * (300 + 600.0 * np.arange(nz + 1))), ("bottom_top_stag",))
        put("QVAPOR", column(0.012 * np.exp(-k / 4)), mass)
        warm = (t > 273.15)[:, None, None] & storm
        cold = (t <= 273.15)[:, None, None] & storm
        put("QRAIN", np.where(warm, 3e-3, 0), mass)
        put("QNRAIN", np.where(warm, 3000.0, 0), mass)
        for name, value in fields.items():
            put(name, np.where(cold, value, 0), mass)
        put("REFL_10CM", np.where(storm, 58.0 - 0.4 * k[:, None, None], -35.0), mass)
        for name, value in (("T2", 297.0), ("TSK", 299.0), ("PSFC", 97500.0)):
            put(name, np.full((ny, nx), value))
        put("XLAT", lat)
        put("XLONG", lon)
    return lat, lon, storm


P3 = {"QICE": 4e-3, "QNICE": 100.0, "QIR": 4e-3, "QIB": 4.5e-6}


def run(binary, monkeypatch, *argv):
    monkeypatch.setattr(awips_export, "require_binary", lambda: binary)
    return awips_export.main(parse(*argv))


def test_a_p3_storm_comes_back_through_netcdf_c_and_eccodes(binary, monkeypatch, tmp_path, capsys):
    nc = pytest.importorskip("netCDF4")
    lat, lon, storm = write_history(tmp_path / "wrfout_d01_2024-05-06_19_00_00", scheme=50, fields=P3)
    out = tmp_path / "out"
    assert run(binary, monkeypatch, str(tmp_path), "--out", str(out), "--native-levels") == 0
    text = capsys.readouterr().out
    assert "finite-particle operator" in text and "not written: hail_psd_ground: " in text
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["experimental"] is True and manifest["simulated"] is True
    stem = out / "WOOF-radar_d01_20240506T190000Z"
    j, i = np.argwhere(storm)[5]
    with nc.Dataset(f"{stem}.nc") as f:
        assert f.Conventions.startswith("CF-") and f["crs"].grid_mapping_name == "lambert_conformal_conic"
        np.testing.assert_allclose(f["lat"][:], lat, atol=1e-5)
        native = f["reflectivity_native"][0]
        expected = np.where(storm, 58.0 - 0.4 * (np.arange(24) + 0.5)[:, None, None], -35.0).astype("f4")
        np.testing.assert_array_equal(native, expected)
        level = {float(h): n for n, h in enumerate(f["height_msl"][:])}
        rain, core = level[1500.0], level[8000.0]
        # Rain below the melting level against a dry hail core above it.
        assert f["zdr"][0, rain, j, i] > 0.8 > 0.5 > abs(f["zdr"][0, core, j, i])
        assert f["kdp"][0, rain, j, i] > 0.3 > abs(f["kdp"][0, core, j, i])
        assert f["hail_diameter"][0, core, j, i] > 0.005 and f["hail_diameter"][0, rain, j, i] == 0
        assert f["hydrometeor_type"][0, core, j, i] == 10 and f["hydrometeor_type"][0, rain, j, i] == 1
        assert np.ma.getmaskarray(f["zdr"][0, rain])[0, 0], "no echo has no differential reflectivity"
        zdr = np.ma.filled(f["zdr"][0].astype("f8"), np.nan)
    ec = pytest.importorskip("eccodes")
    seen = 0
    with open(f"{stem}.grib2", "rb") as stream:
        while (h := ec.codes_grib_new_from_file(stream)) is not None:
            get = lambda key: ec.codes_get_long(h, key)
            if (get("parameterCategory"), get("parameterNumber"), get("typeOfFirstFixedSurface")) == (16, 220, 102):
                assert (get("centre"), get("generatingProcessIdentifier")) == (255, 254)
                ec.codes_set(h, "missingValue", 1e20)
                got = ec.codes_get_values(h).reshape(zdr.shape[1:])
                want = zdr[level[float(get("level"))]]
                np.testing.assert_array_equal(got > 9e19, np.isnan(want))
                assert np.nanmax(np.abs(np.where(got > 9e19, np.nan, got) - want), initial=0) <= 0.00501
                seen += 1
            ec.codes_release(h)
    assert seen > 20


def test_a_field_the_scheme_cannot_give_is_refused_with_its_reason(binary, monkeypatch, tmp_path, capsys):
    write_history(tmp_path / "wrfout_d01_2024-05-06_19_00_00", scheme=6, fields={"QSNOW": 1e-3, "QGRAUP": 3e-3})
    out = tmp_path / "out"
    assert run(binary, monkeypatch, str(tmp_path), "--out", str(out), "--fields", "zdr,hail_diameter") == 2
    assert "hail_diameter: microphysics 6 (WSM6)" in capsys.readouterr().err
    assert not (out / "manifest.json").exists()
    assert run(binary, monkeypatch, str(tmp_path), "--out", str(out), "--fields", "zdr,kdp,rhohv") == 0
    assert "bulk operator" in capsys.readouterr().out


def test_a_reason_is_printed_once_however_many_frames_share_it(capsys):
    import io

    said, out = set(), io.StringIO()
    frame = {"event": "frame", "domain": "d01", "valid": "2024-05-06T19:00:00", "files": [], "seconds": 1.0,
             "operator": "bulk", "omitted": [{"id": "hail_diameter", "reason": "no hail"},
                                             {"id": "hail_diameter_column", "reason": "no hail"}]}
    awips_export._report(frame, out, said)
    awips_export._report(frame, out, said)
    assert out.getvalue().count("not written: hail_diameter, hail_diameter_column: no hail") == 1
    # A frame with the model's own reflectivity alone names no operator.
    awips_export._report({**frame, "operator": "none"}, out, said)
    assert out.getvalue().endswith("1.0 s, no scattering\n")

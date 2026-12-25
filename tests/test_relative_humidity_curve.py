"""A file's relative humidity is read on its producer's own saturation curve.

ECMWF's open-data forecast of 2026-12-21 00Z + 6 h carries temperature,
relative and specific humidity together, and so does NCEP's GFS of the same
hour: the medians below are of ``q(r) / q(file)`` over the globe at 300 to
850 hPa.  Read over water, both came out 16 % too moist at -17 C, 34 % at
-30 C and 67 % at -55 C.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from woof import mapped_source
from woof.ingest import real
from woof.ingest.horiz import relative_humidity_curve
from woof.ingest.preprocess_backend import _era5_rh_to_water_cpu

ROOT = Path(__file__).resolve().parents[1]
T = np.array([213.15, 223.15, 233.15, 243.15, 253.15, 258.15, 263.15, 268.15, 283.15, 303.15])
P = np.full(T.shape, 50000.0)


def _ifs_vapour(t):
    root = np.clip((t - 250.16) / 23.0, 0.0, 1.0)
    water = 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))
    ice = 611.21 * np.exp(22.587 * (t - 273.16) / (t + 0.7))
    return root**2 * water + (1.0 - root**2) * ice


def _specific(vapour, p):
    return 0.622 * vapour / (p - 0.378 * vapour)


def _mapped(rh, saturation):
    return mapped_source._specific_humidity_from_rh(
        mapped_source._relative_humidity_over_water(np.full(T.shape, rh), T, saturation), T, P)


def test_ecmwf_relative_humidity_gives_back_ecmwfs_vapour():
    truth = _specific(0.8 * _ifs_vapour(T), P)
    np.testing.assert_allclose(_mapped(80.0, "ifs_mixed"), truth, rtol=1e-3)
    over_water = _mapped(80.0, "water") / truth
    assert over_water[0] > 1.7 and over_water[3] > 1.3 and over_water[5] > 1.1


def test_supersaturation_over_ice_is_kept():
    # 130 % over ice at -55 C is under water saturation: no clipping at 100 %.
    t, p = np.array([218.15]), np.array([25000.0])
    rh = mapped_source._relative_humidity_over_water(np.array([130.0]), t, "ifs_mixed")
    got = mapped_source._specific_humidity_from_rh(rh, t, p)
    np.testing.assert_allclose(got, _specific(1.3 * _ifs_vapour(t), p), rtol=1e-3)


def test_gfs_curve_is_the_native_gfs_routes_curve():
    native = _era5_rh_to_water_cpu(np.full(T.shape, 80.0), T)
    mapped = mapped_source._relative_humidity_over_water(np.full(T.shape, 80.0), T, "gfs_mixed")
    np.testing.assert_allclose(mapped, native, rtol=2e-6)


def test_native_era5_route_reads_ecmwfs_curve_and_strict_keeps_wps(monkeypatch):
    rh = _era5_rh_to_water_cpu(np.full(T.shape, 80.0), T, curve=relative_humidity_curve("era5_mixed"))
    q = real._saturation_mixing_ratio(T, P, rh)
    truth = _specific(0.8 * _ifs_vapour(T), P)
    np.testing.assert_allclose(q / (1.0 + q), truth, rtol=1e-3)
    from woof import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    assert relative_humidity_curve("era5_mixed") == "gfs_mixed"
    assert relative_humidity_curve("gfs_mixed") == "gfs_mixed"


@pytest.mark.parametrize("curve", ["gfs_mixed", "ifs_mixed"])
def test_card_equals_host_on_both_curves(curve):
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("CUDA device unavailable")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA device unavailable")
    from woof.ingest.horiz import _era5_rh_to_water_gpu
    rng = np.random.default_rng(1221)
    t, rh = rng.uniform(150.0, 330.0, 100000), rng.uniform(0.0, 160.0, 100000)
    card = _era5_rh_to_water_gpu(cp.asarray(rh), cp.asarray(t), curve).get()
    host = _era5_rh_to_water_cpu(rh, t, curve)
    np.testing.assert_array_equal(card.view(np.uint32), host.view(np.uint32))


@pytest.mark.parametrize("dewpoint, temperature", [(274.8, 319.3), (278.15, 308.15), (243.15, 253.15)])
def test_dewpoint_gives_back_its_own_vapour(dewpoint, temperature, monkeypatch):
    p = np.array([95000.0])
    vapour = 611.2 * np.exp(17.67 * (dewpoint - 273.15) / (dewpoint - 29.65))
    truth = 0.622 * vapour / (p - vapour)

    def got():
        rh = real._surface_relative_humidity(np.array([dewpoint]), np.array([temperature]))
        return real._saturation_mixing_ratio(np.array([temperature]), p, rh)

    np.testing.assert_allclose(got(), truth, rtol=1e-12)
    from woof import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", True)
    wps = 100.0 * np.exp(2.5e6 / 461.5 * (1.0 / temperature - 1.0 / dewpoint))
    np.testing.assert_allclose(
        real._surface_relative_humidity(np.array([dewpoint]), np.array([temperature])), wps, rtol=1e-12)


#: Whose relative humidity each mapping reads.
PRODUCER = {
    "gfs": "gfs_mixed", "gdas": "gfs_mixed", "era5": "ifs_mixed", "earth2-pl13-rh": "ifs_mixed",
    "icon": "water", "nam218": "water", "rap": "water", "20crv3": "gfs_mixed",
}


def test_every_mapping_names_its_producers_curve():
    seen = 0
    for path in sorted([*(ROOT / "woof/authorities").glob("*.mapping.json"),
                        *(ROOT / "configs").rglob("*.mapping.json")]):
        for row in json.loads(path.read_text(encoding="utf-8")).get("derivations", []):
            if row["operation"] != "specific_humidity_from_rh":
                continue
            keys = [k for k in ("earth2-pl13-rh", "icon", "nam218", "rap-", "20crv3", "era5", "gdas", "gfs")
                    if k in path.name]
            assert keys, f"{path.name}: say whose relative humidity this is"
            assert row.get("saturation", "water") == PRODUCER[keys[0].rstrip("-")], path.name
            seen += 1
    assert seen >= 15


def test_unknown_curve_is_refused():
    with pytest.raises(ValueError, match="saturation"):
        mapped_source._relative_humidity_over_water(np.array([50.0]), np.array([260.0]), "ice")


#: 20CRv3's own 2 m temperature (K), relative humidity (%), surface pressure (Pa) and specific humidity,
#: 2010-01-15 00Z (NOAA PSL): Yakutsk, Winnipeg, Greenland, Oslo, Moscow, Chicago, Miami.
TWENTIETH_CENTURY = np.array([
    (240.55, 99.17, 100433, 1.7396e-04), (255.55, 99.17, 99228, 8.4396e-04), (256.35, 85.17, 67107, 1.1440e-03),
    (261.15, 98.17, 99604, 1.5040e-03), (262.85, 98.17, 100734, 1.6140e-03), (273.85, 97.17, 99345, 3.9040e-03),
    (292.25, 67.17, 102171, 9.1340e-03)]).T


def test_20crv3_near_surface_humidity_gives_back_the_files_own():
    t, rh, p, q = TWENTIETH_CENTURY
    mapping = json.loads((ROOT / "woof/authorities/rw-wps-20crv3-member-grib2.mapping.json").read_text(encoding="utf-8"))
    row, = [r for r in mapping["derivations"] if r["operation"] == "specific_humidity_from_rh"]

    def ratio(saturation):
        over_water = mapped_source._relative_humidity_over_water(rh, t, saturation)
        return mapped_source._specific_humidity_from_rh(over_water, t, p) / q

    # The file is an ensemble mean: rh and T averaged apart leave up to 7 % (Oslo) where the members differ most.
    np.testing.assert_allclose(ratio(row.get("saturation", "water")), 1.0, atol=0.08)
    assert ratio("water")[0] > 1.3 and ratio("water")[1] > 1.1

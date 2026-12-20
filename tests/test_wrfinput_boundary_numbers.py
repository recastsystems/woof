"""An explicitly imported mass can need a moment absent from its producer."""
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from woof.ingest import handover_numbers, wrfinput
from test_analyzed_scalar_boundaries import _boundary, _cfg, _input, _read

pytestmark = requires_netcdf_bridge


def _case(tmp_path, cfg, *, depth=3.25, fields="QRAIN QNRAIN QSNOW QGRAUP"):
    path = _input(tmp_path / "initial", cfg)
    with netCDF4.Dataset(path, "a") as ds:
        ds.createVariable("DNW", "f4", ("Time", "bottom_top"))[:] = -0.25
        ds["PHB"][0] = np.arange(cfg.nz + 1)[:, None, None] * depth
        ds["T"][:] = 0.
        ds["QSNOW"][:] = 0.
        ds["QGRAUP"][:] = 0.0002
        ds["QNRAIN"][:] = 3400.
    initial = _read(path, cfg)
    # The shared test writer always includes aerosol columns.
    raw = dict(initial.raw)
    for key in ("QNWFA", "QNIFA"):
        raw.setdefault(key, np.zeros_like(raw["QVAPOR"]))
    boundary = _boundary(tmp_path / "edge", SimpleNamespace(
        raw=raw, global_attributes=initial.global_attributes), cfg)
    with netCDF4.Dataset(boundary, "a") as ds:
        ds.GPUWM_LBC_HYDROMETEORS = (
            f"hydrometeor LBC arrays {fields} carry the linear table as prepared "
            "(lbc_hydrometeor_envelope_km = 0)")
        for suffix in ("XS", "XE", "YS", "YE"):
            for key in fields.split():
                for marker in ("B", "BT"):
                    dims = ds[f"QVAPOR_{marker}{suffix}"].dimensions
                    v = ds.createVariable(f"{key}_{marker}{suffix}", "f4", dims)
                    change = np.float32(0.0001 * 13 if key == "QSNOW" else 0.)
                    start = raw[key][0, 0, 0] * np.float32(13)
                    v[0] = start if marker == "B" else change / 60
                    v[1] = start + change if marker == "B" else change / 60
    return dict(path=boundary, restored=initial, cfg=cfg, run_seconds=120,
                forcing_interval_seconds=60)


def _mp10(**kwargs):
    return _cfg(mp_physics=10, aer_init_opt=0, wif_input_opt=0, **kwargs)


@pytest.mark.parametrize("rimed", [0, 1])
def test_linear_import_closes_absent_numbers_at_both_knots(tmp_path, rimed):
    case = _case(tmp_path, _mp10(morr_rimed_ice=rimed))
    # Stretch each layer by half its original depth every 60 s.
    with netCDF4.Dataset(case["path"], "a") as ds:
        for suffix in ("XS", "XE", "YS", "YE"):
            change = np.arange(5)[:, None] * 1.625 * 13.
            ds[f"PH_BT{suffix}"][:] = change / 60.
            ds[f"PH_B{suffix}"][1] = ds[f"PH_B{suffix}"][0] + change
    intervals = wrfinput.read_wrfbdy(**case, use_linear_export=True).intervals
    assert {"ns", "ng"} <= intervals[0].fields.keys()
    for side in ("west", "east", "south", "north"):
        for i, interval in enumerate(intervals):
            fields = interval.fields
            np.testing.assert_array_equal(getattr(fields["nr"], side).value, 3400. * 13.)
            assert "ni" not in fields
            for number, species, mass in (("ns", "snow", 0.0001), ("ng", "graupel", 0.0002)):
                table = getattr(fields[number], side)
                for end in (0, 1):
                    q = mass * (i + end) if number == "ns" else mass
                    rho = 1. / (1. + 0.5 * (i + end))
                    expected = handover_numbers.morrison_number_per_kg(
                        species, q, rho, 290., rimed=rimed) if q else 0.
                    np.testing.assert_allclose(
                        (table.value + 60 * end * table.tendency) / 13., expected, rtol=2e-6)


def test_mass_only_export_uses_destination_number_policy(tmp_path):
    case = _case(tmp_path, _mp10(), fields="QRAIN QICE")
    derived = set()
    result = wrfinput.read_wrfbdy(**case, use_linear_export=True, derived_numbers=derived)
    assert derived == {"nr", "ni"}
    fields = result.intervals[0].fields
    raw = case["restored"].raw
    factor = 1. + (461.6 / 287.) * raw["QVAPOR"][0, 0, 0]
    temperature = 300. * (287. * 300. * factor / 1.e5) ** 0.4
    for key, kind, name in (("nr", "rain", "QRAIN"), ("ni", "ice", "QICE")):
        expected = handover_numbers.morrison_number_per_kg(
            kind, raw[name][0, 0, 0], 1., temperature)
        np.testing.assert_allclose(fields[key].south.value / 13., expected, rtol=2e-6)


@pytest.mark.parametrize("mp,volume", [(38, "qvolg"), (900, "volg")])
def test_thompson_graupel_hail_and_tempo_take_their_numbers_and_graupel_volume(
        tmp_path, mp, volume):
    """An export made before 3.0.16 holds these schemes' masses alone."""
    cfg = _cfg(mp_physics=mp, aer_init_opt=0, wif_input_opt=0)
    case = _case(tmp_path, cfg, fields="QCLOUD QRAIN QICE QSNOW QGRAUP")
    derived = set()
    intervals = wrfinput.read_wrfbdy(
        **case, use_linear_export=True, derived_numbers=derived).intervals
    assert derived == {"nc", "nr", "ni", "ng", volume}
    number, held = handover_numbers.graupel_moments(mp, np.float32(0.0002), 1.)
    for interval in intervals:
        for side in ("west", "east", "south", "north"):
            table = {name: getattr(interval.fields[name], side) for name in derived}
            for name in ("nc", "nr", "ni"):
                assert (table[name].value > 0).all(), name
            for end in (0, 1):
                for name, expected in (("ng", number), (volume, held)):
                    np.testing.assert_allclose(
                        (table[name].value + 60 * end * table[name].tendency) / 13.,
                        expected, rtol=2e-6)
    case["cfg"] = _cfg(mp_physics=mp, aer_init_opt=0, wif_input_opt=0,
                       hydrometeor_handover_numbers=False)
    fields = wrfinput.read_wrfbdy(**case, use_linear_export=True).intervals[0].fields
    assert "qg" in fields and derived.isdisjoint(fields)


def test_single_moment_snow_in_source_scheme_stays_single_moment(tmp_path):
    case = _case(tmp_path, _cfg())
    fields = wrfinput.read_wrfbdy(**case, use_linear_export=True).intervals[0].fields
    assert {"qs", "qg"} <= fields.keys()
    assert {"ns", "ng"}.isdisjoint(fields)


def test_linear_import_leaves_other_routes_alone(tmp_path):
    case = _case(tmp_path, _mp10())
    fields = wrfinput.read_wrfbdy(**case).intervals[0].fields
    assert {"qs", "qg", "ns", "ng"}.isdisjoint(fields)
    case["cfg"] = _mp10(hydrometeor_handover_numbers=False)
    fields = wrfinput.read_wrfbdy(**case, use_linear_export=True).intervals[0].fields
    assert {"qs", "qg"} <= fields.keys()
    assert {"ns", "ng"}.isdisjoint(fields)


def test_invalid_layer_cannot_supply_missing_number(tmp_path):
    case = _case(tmp_path, _mp10(), depth=0.)
    with pytest.raises(ValueError, match="layer thickness"):
        wrfinput.read_wrfbdy(**case, use_linear_export=True)
